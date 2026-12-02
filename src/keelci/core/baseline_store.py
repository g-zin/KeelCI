"""Immutable baseline snapshot storage across local directory, GitHub Releases, and OCI GHCR."""

from __future__ import annotations

import base64
import contextlib
import http.client
import json
import math
import os
import re
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import yaml
from pydantic import Field, ValidationError, field_validator, model_validator

from keelci.manifest.canonical import (
    CanonicalizationError,
    canonical_json_bytes,
    sha256_bytes,
    sha256_canonical,
)
from keelci.manifest.schema import SHA256_PATTERN, HarnessLock, StrictModel
from keelci.protocols import KeelCIError

DEFAULT_LOCAL_STORE_DIR = Path(".keelci") / "baselines"

_SHA256_RE = re.compile(SHA256_PATTERN)
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_URI_TEMPLATE_SUFFIX_RE = re.compile(r"\{[^}]*\}$")
_SAFE_ASSET_CHARS_RE = re.compile(r"[^A-Za-z0-9._-]+")
_AUTH_PARAM_RE = re.compile(r'([A-Za-z0-9_-]+)=("([^"]*)"|[^,\s]+)')

_RESERVED_ARTIFACT_NAMES: frozenset[str] = frozenset(
    {"harness.lock.yaml", "baseline-manifest.json"}
)
_REDIRECT_STATUS_CODES: frozenset[int] = frozenset({301, 302, 303, 307, 308})
_MAX_REDIRECTS = 5

_OCI_MANIFEST_MEDIA_TYPE = "application/vnd.oci.image.manifest.v1+json"
_OCI_DOCKER_MANIFEST_MEDIA_TYPE = "application/vnd.docker.distribution.manifest.v2+json"
_OCI_EMPTY_CONFIG_MEDIA_TYPE = "application/vnd.oci.empty.v1+json"
_OCI_EMPTY_CONFIG_BYTES = b"{}"
_OCI_EMPTY_CONFIG_DIGEST = sha256_bytes(_OCI_EMPTY_CONFIG_BYTES)
_KEELCI_ARTIFACT_TYPE = "application/vnd.keelci.baseline.v1"
_KEELCI_LOCK_MEDIA_TYPE = "application/vnd.keelci.harness-lock.v2+yaml"
_KEELCI_MANIFEST_MEDIA_TYPE = "application/vnd.keelci.baseline-manifest.v1+json"

_STDLIB_URLOPEN = urllib.request.urlopen


class BaselineIntegrityError(KeelCIError, ValueError):
    """Raised on ``lock_sha256`` mismatch, tampered baseline artifacts, or invalid config."""


class BaselineIOError(KeelCIError, OSError):
    """Raised on local filesystem, network, HTTP, auth, or missing baseline lookup failures."""


def _reject_non_finite_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant is forbidden: {token!r}")


def _parse_strict_json_bytes(raw: bytes, *, source: str) -> Any:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise BaselineIntegrityError(f"Invalid UTF-8 in {source}: {exc}") from exc
    try:
        return json.loads(text, parse_constant=_reject_non_finite_constant)
    except (json.JSONDecodeError, ValueError) as exc:
        raise BaselineIntegrityError(f"Invalid JSON in {source}: {exc}") from exc


def _redact_url_credentials(url: str) -> str:
    """Strip userinfo and query strings from URLs before embedding them in error messages."""
    try:
        parts = urllib.parse.urlsplit(url)
        host = parts.hostname or ""
        port = parts.port
    except ValueError:
        return "<invalid-url>"
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = f"{host}:{port}" if port is not None else host
    return urllib.parse.urlunsplit((parts.scheme, netloc, parts.path, "", ""))


def _validate_tag_value(tag: str, *, field_name: str = "tag") -> str:
    if not isinstance(tag, str) or not tag:
        raise ValueError(f"{field_name} must be a non-empty string")
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in tag):
        raise ValueError(f"{field_name} must not contain whitespace or control characters: {tag!r}")
    if "\\" in tag or "\x00" in tag:
        raise ValueError(f"{field_name} contains forbidden path separator/NUL: {tag!r}")
    if tag.startswith("/") or tag.endswith("/") or tag.startswith("."):
        raise ValueError(f"{field_name} must not start with '/' or '.' or end with '/': {tag!r}")
    if ".." in tag:
        raise ValueError(f"{field_name} must not contain '..': {tag!r}")
    if tag.startswith("sha256:"):
        raise ValueError(f"{field_name} must not start with 'sha256:': {tag!r}")
    segments = tag.split("/")
    if any(seg in {"", ".", ".."} for seg in segments):
        raise ValueError(f"{field_name} contains invalid path segment: {tag!r}")
    return tag


def _validate_artifact_name_value(name: str) -> str:
    if not isinstance(name, str) or not name:
        raise ValueError("Artifact name must be a non-empty relative POSIX path")
    if "\x00" in name or "\\" in name:
        raise ValueError(f"Artifact name contains forbidden '\\' or NUL: {name!r}")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in name):
        raise ValueError(f"Artifact name contains control characters: {name!r}")
    if name.startswith("/") or name.endswith("/"):
        raise ValueError(f"Artifact name must be a relative POSIX file path: {name!r}")
    if _WINDOWS_DRIVE_RE.match(name):
        raise ValueError(f"Artifact name must not include a Windows drive prefix: {name!r}")
    segments = name.split("/")
    if any(seg in {"", ".", ".."} for seg in segments):
        raise ValueError(f"Artifact name contains unsafe path segment: {name!r}")
    if name in _RESERVED_ARTIFACT_NAMES:
        raise ValueError(f"Artifact name {name!r} is reserved for baseline bundle metadata")
    return name


def _validate_sha256_digest(value: str, *, field_name: str = "sha256") -> str:
    if not isinstance(value, str) or not _SHA256_RE.match(value):
        raise BaselineIntegrityError(
            f"Invalid {field_name} {value!r}: expected 'sha256:<64 lowercase hex chars>'"
        )
    return value


class BaselineArtifact(StrictModel):
    """Single content-addressed auxiliary artifact bundled with a ``HarnessLock``."""

    name: str
    sha256: str = Field(pattern=SHA256_PATTERN)
    size_bytes: int = Field(ge=0)
    media_type: str = "application/octet-stream"

    @field_validator("name")
    @classmethod
    def _check_name(cls, value: str) -> str:
        return _validate_artifact_name_value(value)

    @field_validator("media_type")
    @classmethod
    def _check_media_type(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Artifact media_type must be non-empty")
        return value


class BaselineManifest(StrictModel):
    """Immutable baseline bundle manifest linking ``HarnessLock`` and artifact digests."""

    schema_version: Literal["1.0"] = "1.0"
    tag: str
    lock_sha256: str = Field(pattern=SHA256_PATTERN)
    lock_file_sha256: str = Field(pattern=SHA256_PATTERN)
    created_at: datetime
    anchor_tag: str | None = None
    artifacts: list[BaselineArtifact] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("tag")
    @classmethod
    def _check_tag(cls, value: str) -> str:
        return _validate_tag_value(value, field_name="tag")

    @field_validator("anchor_tag")
    @classmethod
    def _check_anchor_tag(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_tag_value(value, field_name="anchor_tag")

    @field_validator("created_at")
    @classmethod
    def _normalize_created_at(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)

    @field_validator("metadata")
    @classmethod
    def _check_finite_metadata(cls, value: dict[str, Any]) -> dict[str, Any]:
        try:
            canonical_json_bytes(value)
        except CanonicalizationError as exc:
            raise ValueError(f"Manifest metadata must be finite JSON: {exc}") from exc
        return value

    @model_validator(mode="after")
    def _check_unique_artifacts(self) -> BaselineManifest:
        seen: set[str] = set()
        for artifact in self.artifacts:
            if artifact.name in seen:
                raise ValueError(f"Duplicate artifact name in BaselineManifest: {artifact.name!r}")
            seen.add(artifact.name)
        return self


class BaselineSnapshot(StrictModel):
    """Verified baseline snapshot descriptor returned by ``push`` and ``pull``."""

    tag: str
    lock_sha256: str = Field(pattern=SHA256_PATTERN)
    manifest_sha256: str = Field(pattern=SHA256_PATTERN)
    backend: Literal["local_dir", "github_release", "oci_ghcr"]
    location: str
    lock: HarnessLock
    manifest: BaselineManifest
    lock_path: Path | None = None
    artifacts: dict[str, Path] = Field(default_factory=dict)


@runtime_checkable
class BaselineStoreProtocol(Protocol):
    """Protocol implemented by all immutable KeelCI baseline storage backends."""

    def push(
        self,
        lock: HarnessLock | Path,
        tag: str,
        *,
        artifacts: Mapping[str, Path] | None = None,
        anchor_tag: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        overwrite: bool = False,
    ) -> BaselineSnapshot:
        """Push a sealed ``HarnessLock`` and optional artifacts under an immutable tag."""
        ...

    def pull(
        self,
        reference: str,
        dest_dir: Path,
        *,
        expected_lock_sha256: str | None = None,
    ) -> BaselineSnapshot:
        """Pull, verify integrity, and atomically promote a baseline into ``dest_dir``."""
        ...

    def exists(self, reference: str) -> bool:
        """Return True if ``reference`` exists in the baseline store."""
        ...


BaselineStoreBackend = BaselineStoreProtocol


@dataclass(frozen=True, slots=True)
class HttpRequest:
    """Minimal stdlib-compatible HTTP request passed across ``HttpTransportProtocol``."""

    method: str
    url: str
    headers: dict[str, str] = field(default_factory=dict)
    body: bytes | None = None
    timeout_s: float = 30.0


@dataclass(frozen=True, slots=True)
class HttpResponse:
    """HTTP response returned by ``HttpTransportProtocol``."""

    status_code: int
    headers: dict[str, str] = field(default_factory=dict)
    body: bytes = b""

    def get_header(self, name: str, default: str | None = None) -> str | None:
        """Return the header value matching ``name`` case-insensitively."""
        target = name.lower()
        for key, value in self.headers.items():
            if key.lower() == target:
                return value
        return default


@runtime_checkable
class HttpTransportProtocol(Protocol):
    """Injectable HTTP transport protocol enabling 100% offline remote backend testing."""

    def send(self, request: HttpRequest) -> HttpResponse:
        """Execute an HTTP request and return an ``HttpResponse``."""
        ...


class _CallableHttpTransport:
    """Adapter wrapping a ``Callable[[HttpRequest], HttpResponse]`` as ``HttpTransportProtocol``."""

    def __init__(self, fn: Callable[[HttpRequest], HttpResponse]) -> None:
        self._fn = fn

    def send(self, request: HttpRequest) -> HttpResponse:
        return self._fn(request)


TransportArg = HttpTransportProtocol | Callable[[HttpRequest], HttpResponse] | None


def _resolve_transport(transport: TransportArg) -> HttpTransportProtocol:
    if transport is None:
        return UrllibHttpTransport()
    if isinstance(transport, HttpTransportProtocol):
        return transport
    if callable(transport):
        return _CallableHttpTransport(transport)
    raise TypeError(
        f"transport must implement HttpTransportProtocol or be callable, got {type(transport)!r}"
    )


def _normalize_origin(url: str) -> tuple[str, str, int | None]:
    try:
        parts = urllib.parse.urlsplit(url)
        scheme = parts.scheme.lower()
        host = (parts.hostname or "").lower()
        port = parts.port
    except ValueError as exc:
        raise BaselineIOError(
            f"Invalid URL {_redact_url_credentials(url)}: {exc}"
        ) from exc
    if port is None:
        if scheme == "https":
            port = 443
        elif scheme == "http":
            port = 80
    return (scheme, host, port)


def _prepare_redirect_request(
    request: HttpRequest,
    status_code: int,
    location: str,
) -> HttpRequest:
    next_url = urllib.parse.urljoin(request.url, location)
    parts = urllib.parse.urlsplit(next_url)
    if parts.scheme.lower() not in {"http", "https"}:
        raise BaselineIOError(
            f"Unsupported redirect scheme in {_redact_url_credentials(next_url)}"
        )

    same_origin = _normalize_origin(request.url) == _normalize_origin(next_url)
    method = request.method.upper()
    body = request.body

    if status_code in {301, 302, 303} and method not in {"GET", "HEAD"}:
        method = "GET"
        body = None

    dropped_headers = {"content-length", "content-type"} if body is None else set()
    if not same_origin:
        dropped_headers.update({"authorization", "cookie"})

    next_headers = {
        k: v for k, v in request.headers.items() if k.lower() not in dropped_headers
    }
    return HttpRequest(
        method=method,
        url=next_url,
        headers=next_headers,
        body=body,
        timeout_s=request.timeout_s,
    )


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Disable urllib auto-redirects so ``UrllibHttpTransport.send`` handles them."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        return None


class UrllibHttpTransport:
    """Python 3.12 stdlib HTTP transport wrapping ``urllib.request.urlopen``."""

    def __init__(self, *, follow_redirects: bool = True) -> None:
        self.follow_redirects = follow_redirects
        self._opener = urllib.request.build_opener(_NoRedirectHandler())

    def _send_once(self, request: HttpRequest) -> HttpResponse:
        try:
            req = urllib.request.Request(
                url=request.url,
                data=request.body,
                headers=dict(request.headers),
                method=request.method.upper(),
            )
            if urllib.request.urlopen is _STDLIB_URLOPEN:
                resp = self._opener.open(req, timeout=request.timeout_s)
            else:
                resp = urllib.request.urlopen(req, timeout=request.timeout_s)
            with resp:
                status = int(getattr(resp, "status", None) or resp.getcode() or 200)
                resp_headers = dict(resp.headers.items()) if resp.headers is not None else {}
                body = resp.read()
                return HttpResponse(status_code=status, headers=resp_headers, body=body)
        except urllib.error.HTTPError as exc:
            try:
                err_headers = dict(exc.headers.items()) if exc.headers is not None else {}
                try:
                    err_body = exc.read()
                except OSError:
                    err_body = b""
                return HttpResponse(
                    status_code=int(exc.code),
                    headers=err_headers,
                    body=err_body,
                )
            finally:
                with contextlib.suppress(OSError):
                    exc.close()
        except BaselineIOError:
            raise
        except (
            urllib.error.URLError,
            TimeoutError,
            http.client.HTTPException,
            OSError,
            ValueError,
        ) as exc:
            redacted = _redact_url_credentials(request.url)
            raise BaselineIOError(
                f"HTTP transport error for {request.method.upper()} {redacted}: {exc}"
            ) from exc

    def send(self, request: HttpRequest) -> HttpResponse:
        """Send ``request``, returning ``HttpResponse`` even on HTTP 4xx/5xx statuses."""
        current = request
        for _ in range(_MAX_REDIRECTS + 1):
            resp = self._send_once(current)
            if (
                self.follow_redirects
                and resp.status_code in _REDIRECT_STATUS_CODES
                and (location := resp.get_header("Location")) is not None
            ):
                current = _prepare_redirect_request(current, resp.status_code, location)
                continue
            return resp
        redacted = _redact_url_credentials(request.url)
        raise BaselineIOError(
            f"Exceeded maximum redirects ({_MAX_REDIRECTS}) for {request.method.upper()} {redacted}"
        )


def _send_with_redirects(
    transport: HttpTransportProtocol,
    request: HttpRequest,
) -> HttpResponse:
    """Follow 30x redirects at the backend layer so injected mock transports behave identically."""
    current = request
    for _ in range(_MAX_REDIRECTS + 1):
        resp = transport.send(current)
        if (
            resp.status_code in _REDIRECT_STATUS_CODES
            and (location := resp.get_header("Location")) is not None
        ):
            current = _prepare_redirect_request(current, resp.status_code, location)
            continue
        return resp
    redacted = _redact_url_credentials(request.url)
    raise BaselineIOError(
        f"Exceeded maximum redirects ({_MAX_REDIRECTS}) for {request.method.upper()} {redacted}"
    )


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    """Write ``data`` to a temp file in ``target.parent`` and atomically ``os.replace``."""
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise BaselineIOError(f"Failed creating directory for {target}: {exc}") from exc

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(data)
            handle.flush()
            with contextlib.suppress(OSError):
                os.fsync(handle.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
    except OSError as exc:
        raise BaselineIOError(f"Atomic write failed for {target}: {exc}") from exc
    finally:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)


def _cleanup_empty_dirs(start_dir: Path, stop_dir: Path) -> None:
    current = start_dir
    while current != stop_dir and current.is_relative_to(stop_dir):
        try:
            current.rmdir()
        except OSError:
            break
        current = current.parent


def _atomic_promote_bundle(dest_dir: Path, files: Mapping[str, bytes]) -> dict[Path, Path]:
    """Atomically promote verified files into ``dest_dir``, rolling back cleanly on error."""
    try:
        dest_dir.mkdir(parents=True, exist_ok=True)
        resolved_root = dest_dir.resolve()
    except OSError as exc:
        raise BaselineIOError(f"Failed preparing destination directory {dest_dir}: {exc}") from exc

    resolved_targets: list[tuple[Path, bytes]] = []
    for rel_name, payload in files.items():
        if rel_name not in _RESERVED_ARTIFACT_NAMES:
            try:
                _validate_artifact_name_value(rel_name)
            except ValueError as exc:
                raise BaselineIntegrityError(str(exc)) from exc
        target = dest_dir / rel_name
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            resolved_target = target.resolve()
        except OSError as exc:
            raise BaselineIOError(
                f"Failed preparing target path {target}: {exc}"
            ) from exc
        if not resolved_target.is_relative_to(resolved_root) or resolved_target == resolved_root:
            raise BaselineIntegrityError(
                f"Target path {rel_name!r} escapes destination directory {dest_dir}"
            )
        if target.exists() and target.is_dir():
            raise BaselineIOError(f"Destination path {target} is an existing directory")
        resolved_targets.append((target, payload))

    staged: list[tuple[Path, Path]] = []
    promoted_backups: list[tuple[Path, bytes | None]] = []

    try:
        # Phase 1: Write and fsync all temporary files before replacing any destination file.
        for target, payload in resolved_targets:
            tmp_path: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="wb",
                    dir=target.parent,
                    prefix=f".{target.name}.",
                    suffix=".tmp",
                    delete=False,
                ) as handle:
                    tmp_path = Path(handle.name)
                    handle.write(payload)
                    handle.flush()
                    with contextlib.suppress(OSError):
                        os.fsync(handle.fileno())
                staged.append((tmp_path, target))
            except OSError as exc:
                if tmp_path is not None:
                    with contextlib.suppress(OSError):
                        tmp_path.unlink(missing_ok=True)
                raise BaselineIOError(f"Failed staging file {target}: {exc}") from exc

        # Phase 2: Snapshot pre-existing files and promote via os.replace.
        promoted_map: dict[Path, Path] = {}
        while staged:
            tmp_path, target = staged.pop(0)
            try:
                prior_bytes = target.read_bytes() if target.exists() else None
                os.replace(tmp_path, target)
                promoted_backups.append((target, prior_bytes))
                promoted_map[target] = target
            except OSError as exc:
                with contextlib.suppress(OSError):
                    tmp_path.unlink(missing_ok=True)
                # Roll back all files actually replaced in this batch.
                for prev_target, prev_bytes in reversed(promoted_backups):
                    with contextlib.suppress(OSError):
                        if prev_bytes is None:
                            prev_target.unlink(missing_ok=True)
                            _cleanup_empty_dirs(prev_target.parent, dest_dir)
                        else:
                            _atomic_write_bytes(prev_target, prev_bytes)
                raise BaselineIOError(f"Failed promoting file {target}: {exc}") from exc
        return promoted_map
    finally:
        for leftover_tmp, _ in staged:
            with contextlib.suppress(OSError):
                leftover_tmp.unlink(missing_ok=True)


@dataclass(frozen=True, slots=True)
class _PreparedPushBundle:
    tag: str
    lock: HarnessLock
    lock_bytes: bytes
    manifest: BaselineManifest
    manifest_bytes: bytes
    manifest_sha256: str
    artifact_blobs: dict[str, bytes]


def _assert_finite_floats(value: Any, *, source: str) -> None:
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            raise BaselineIntegrityError(
                f"Non-finite float {value!r} is forbidden in {source}"
            )
        return
    if isinstance(value, Mapping):
        for k, v in value.items():
            _assert_finite_floats(k, source=source)
            _assert_finite_floats(v, source=source)
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _assert_finite_floats(item, source=source)


def _parse_and_verify_lock_bytes(lock_bytes: bytes, *, source: str) -> HarnessLock:
    try:
        text = lock_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise BaselineIntegrityError(f"Invalid UTF-8 in {source}: {exc}") from exc
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise BaselineIntegrityError(f"Invalid YAML in {source}: {exc}") from exc
    if not isinstance(raw, dict):
        kind = "empty" if raw is None else type(raw).__name__
        raise BaselineIntegrityError(f"Lockfile {source} must contain a YAML mapping, got {kind}")
    _assert_finite_floats(raw, source=source)
    try:
        lock = HarnessLock.model_validate(raw)
    except (ValidationError, ValueError) as exc:
        raise BaselineIntegrityError(f"Invalid HarnessLock schema in {source}: {exc}") from exc
    if not lock.verify_integrity():
        raise BaselineIntegrityError(
            f"HarnessLock integrity check failed for {source}: "
            f"recorded={lock.lock_sha256}, computed={lock.compute_lock_sha256()}"
        )
    return lock


def _parse_manifest_bytes(manifest_bytes: bytes, *, source: str) -> BaselineManifest:
    raw = _parse_strict_json_bytes(manifest_bytes, source=source)
    if not isinstance(raw, dict):
        raise BaselineIntegrityError(
            f"BaselineManifest in {source} must be a JSON object, got {type(raw).__name__}"
        )
    try:
        return BaselineManifest.model_validate(raw)
    except (ValidationError, ValueError) as exc:
        raise BaselineIntegrityError(
            f"Invalid BaselineManifest schema in {source}: {exc}"
        ) from exc


def _manifests_match_bundle(existing: BaselineManifest, candidate: BaselineManifest) -> bool:
    if existing.lock_sha256 != candidate.lock_sha256:
        return False
    if existing.lock_file_sha256 != candidate.lock_file_sha256:
        return False
    if existing.anchor_tag != candidate.anchor_tag:
        return False
    existing_items = sorted((a.name, a.sha256, a.size_bytes) for a in existing.artifacts)
    candidate_items = sorted((a.name, a.sha256, a.size_bytes) for a in candidate.artifacts)
    return existing_items == candidate_items


def _prepare_push_bundle(
    lock: HarnessLock | Path,
    tag: str,
    *,
    artifacts: Mapping[str, Path] | None = None,
    anchor_tag: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> _PreparedPushBundle:
    try:
        validated_tag = _validate_tag_value(tag, field_name="tag")
        if anchor_tag is not None:
            _validate_tag_value(anchor_tag, field_name="anchor_tag")
    except ValueError as exc:
        raise BaselineIntegrityError(str(exc)) from exc

    if isinstance(lock, Path):
        try:
            lock_bytes = lock.read_bytes()
        except OSError as exc:
            raise BaselineIOError(f"Failed reading lockfile {lock}: {exc}") from exc
        verified_lock = _parse_and_verify_lock_bytes(lock_bytes, source=str(lock))
    elif isinstance(lock, HarnessLock):
        _assert_finite_floats(lock.model_dump(mode="python"), source="HarnessLock")
        if not lock.verify_integrity():
            raise BaselineIntegrityError(
                "HarnessLock must be sealed with a valid lock_sha256 before push"
            )
        verified_lock = lock
        dumped = yaml.safe_dump(
            verified_lock.model_dump(mode="json"),
            sort_keys=False,
            allow_unicode=True,
        )
        lock_bytes = dumped.encode("utf-8")
    else:
        raise BaselineIntegrityError(
            f"lock must be a HarnessLock or Path, got {type(lock)!r}"
        )

    artifact_entries: list[BaselineArtifact] = []
    artifact_blobs: dict[str, bytes] = {}
    for raw_name, src_path in sorted((artifacts or {}).items(), key=lambda kv: kv[0]):
        try:
            clean_name = _validate_artifact_name_value(raw_name)
        except ValueError as exc:
            raise BaselineIntegrityError(str(exc)) from exc
        path_obj = Path(src_path)
        try:
            if not path_obj.is_file():
                raise BaselineIOError(
                    f"Artifact source {path_obj} for {clean_name!r} does not exist or is not a file"
                )
            blob = path_obj.read_bytes()
        except OSError as exc:
            if isinstance(exc, BaselineIOError):
                raise
            raise BaselineIOError(
                f"Failed reading artifact {clean_name!r} from {path_obj}: {exc}"
            ) from exc
        artifact_blobs[clean_name] = blob
        artifact_entries.append(
            BaselineArtifact(
                name=clean_name,
                sha256=sha256_bytes(blob),
                size_bytes=len(blob),
            )
        )

    meta_dict = dict(metadata) if metadata is not None else {}
    try:
        manifest = BaselineManifest(
            tag=validated_tag,
            lock_sha256=verified_lock.lock_sha256,
            lock_file_sha256=sha256_bytes(lock_bytes),
            created_at=datetime.now(UTC),
            anchor_tag=anchor_tag,
            artifacts=artifact_entries,
            metadata=meta_dict,
        )
    except (ValidationError, ValueError) as exc:
        raise BaselineIntegrityError(f"Invalid BaselineManifest parameters: {exc}") from exc

    manifest_dict = manifest.model_dump(mode="json")
    manifest_bytes = json.dumps(
        manifest_dict, indent=2, sort_keys=True, allow_nan=False
    ).encode("utf-8")
    manifest_sha256 = sha256_canonical(manifest_dict)

    return _PreparedPushBundle(
        tag=validated_tag,
        lock=verified_lock,
        lock_bytes=lock_bytes,
        manifest=manifest,
        manifest_bytes=manifest_bytes,
        manifest_sha256=manifest_sha256,
        artifact_blobs=artifact_blobs,
    )


def _verify_and_promote_pull(
    dest_dir: Path,
    *,
    reference: str,
    expected_tag: str | None,
    expected_lock_sha256: str | None,
    manifest_bytes: bytes,
    lock_bytes: bytes,
    artifact_blobs: Mapping[str, bytes],
    backend_name: Literal["local_dir", "github_release", "oci_ghcr"],
    location: str,
) -> BaselineSnapshot:
    if expected_lock_sha256 is not None:
        _validate_sha256_digest(expected_lock_sha256, field_name="expected_lock_sha256")

    manifest = _parse_manifest_bytes(manifest_bytes, source=f"{reference}:baseline-manifest.json")

    if expected_tag is not None and manifest.tag != expected_tag:
        raise BaselineIntegrityError(
            f"Baseline manifest tag mismatch: expected {expected_tag!r}, got {manifest.tag!r}"
        )
    if expected_lock_sha256 is not None and manifest.lock_sha256 != expected_lock_sha256:
        raise BaselineIntegrityError(
            f"Baseline lock_sha256 mismatch for {reference!r}: "
            f"expected {expected_lock_sha256}, got {manifest.lock_sha256}"
        )

    actual_lock_file_sha256 = sha256_bytes(lock_bytes)
    if actual_lock_file_sha256 != manifest.lock_file_sha256:
        raise BaselineIntegrityError(
            f"harness.lock.yaml file digest mismatch for {reference!r}: "
            f"expected {manifest.lock_file_sha256}, got {actual_lock_file_sha256}"
        )

    verified_lock = _parse_and_verify_lock_bytes(
        lock_bytes, source=f"{reference}:harness.lock.yaml"
    )
    if verified_lock.lock_sha256 != manifest.lock_sha256:
        raise BaselineIntegrityError(
            f"harness.lock.yaml lock_sha256 ({verified_lock.lock_sha256}) disagrees with "
            f"manifest lock_sha256 ({manifest.lock_sha256})"
        )

    bundle_files: dict[str, bytes] = {
        "baseline-manifest.json": manifest_bytes,
        "harness.lock.yaml": lock_bytes,
    }
    for artifact in manifest.artifacts:
        if artifact.name not in artifact_blobs:
            raise BaselineIntegrityError(
                f"Missing artifact {artifact.name!r} declared in baseline manifest"
            )
        blob = artifact_blobs[artifact.name]
        if len(blob) != artifact.size_bytes:
            raise BaselineIntegrityError(
                f"Artifact {artifact.name!r} byte size mismatch: "
                f"expected {artifact.size_bytes}, got {len(blob)}"
            )
        actual_blob_sha = sha256_bytes(blob)
        if actual_blob_sha != artifact.sha256:
            raise BaselineIntegrityError(
                f"Artifact {artifact.name!r} SHA-256 mismatch: "
                f"expected {artifact.sha256}, got {actual_blob_sha}"
            )
        bundle_files[artifact.name] = blob

    _atomic_promote_bundle(dest_dir, bundle_files)

    manifest_sha256 = sha256_canonical(manifest.model_dump(mode="json"))
    pulled_artifacts = {artifact.name: dest_dir / artifact.name for artifact in manifest.artifacts}
    return BaselineSnapshot(
        tag=manifest.tag,
        lock_sha256=verified_lock.lock_sha256,
        manifest_sha256=manifest_sha256,
        backend=backend_name,
        location=location,
        lock=verified_lock,
        manifest=manifest,
        lock_path=dest_dir / "harness.lock.yaml",
        artifacts=pulled_artifacts,
    )


class LocalDirBackend:
    """Content-addressed local filesystem immutable baseline store."""

    def __init__(self, root_dir: Path = DEFAULT_LOCAL_STORE_DIR) -> None:
        self.root_dir = Path(root_dir)

    def _blob_path(self, sha256_digest: str) -> Path:
        validated = _validate_sha256_digest(sha256_digest)
        hex_part = validated.split(":", 1)[1]
        return self.root_dir / "blobs" / "sha256" / hex_part

    def _tag_manifest_path(self, tag: str) -> Path:
        try:
            validated = _validate_tag_value(tag)
        except ValueError as exc:
            raise BaselineIntegrityError(str(exc)) from exc
        encoded = urllib.parse.quote(validated, safe="A-Za-z0-9._-")
        return self.root_dir / "manifests" / f"{encoded}.json"

    def _digest_manifest_path(self, sha256_digest: str) -> Path:
        validated = _validate_sha256_digest(sha256_digest)
        hex_part = validated.split(":", 1)[1]
        return self.root_dir / "by-digest" / f"{hex_part}.json"

    def _write_cas_blob(self, digest: str, payload: bytes) -> None:
        blob_path = self._blob_path(digest)
        if blob_path.exists():
            try:
                existing = blob_path.read_bytes()
            except OSError as exc:
                raise BaselineIOError(f"Failed reading CAS blob {blob_path}: {exc}") from exc
            actual = sha256_bytes(existing)
            if actual != digest:
                raise BaselineIntegrityError(
                    f"Corrupted CAS blob at {blob_path}: expected {digest}, got {actual}"
                )
            return
        _atomic_write_bytes(blob_path, payload)

    def exists(self, reference: str) -> bool:
        """Return True if ``reference`` (tag or ``sha256:<hex>``) exists in local store."""
        if reference.startswith("sha256:"):
            return self._digest_manifest_path(reference).is_file()
        return self._tag_manifest_path(reference).is_file()

    def push(
        self,
        lock: HarnessLock | Path,
        tag: str,
        *,
        artifacts: Mapping[str, Path] | None = None,
        anchor_tag: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        overwrite: bool = False,
    ) -> BaselineSnapshot:
        """Atomically store ``lock`` and ``artifacts`` under ``tag`` in ``self.root_dir``."""
        bundle = _prepare_push_bundle(
            lock,
            tag,
            artifacts=artifacts,
            anchor_tag=anchor_tag,
            metadata=metadata,
        )
        tag_manifest_path = self._tag_manifest_path(bundle.tag)
        digest_manifest_path = self._digest_manifest_path(bundle.manifest.lock_sha256)

        if tag_manifest_path.exists():
            try:
                existing_bytes = tag_manifest_path.read_bytes()
            except OSError as exc:
                raise BaselineIOError(
                    f"Failed reading existing manifest {tag_manifest_path}: {exc}"
                ) from exc
            existing_manifest = _parse_manifest_bytes(
                existing_bytes, source=str(tag_manifest_path)
            )
            if not overwrite:
                if not _manifests_match_bundle(existing_manifest, bundle.manifest):
                    raise BaselineIntegrityError(
                        f"Immutable baseline tag {bundle.tag!r} already exists with "
                        f"lock_sha256={existing_manifest.lock_sha256}; "
                        f"cannot overwrite with {bundle.manifest.lock_sha256}"
                    )
                # Ensure CAS blobs and by-digest index exist before returning idempotently.
                self._write_cas_blob(bundle.manifest.lock_file_sha256, bundle.lock_bytes)
                for art in bundle.manifest.artifacts:
                    self._write_cas_blob(art.sha256, bundle.artifact_blobs[art.name])
                if not digest_manifest_path.exists():
                    _atomic_write_bytes(digest_manifest_path, existing_bytes)
                existing_sha = sha256_canonical(existing_manifest.model_dump(mode="json"))
                return BaselineSnapshot(
                    tag=existing_manifest.tag,
                    lock_sha256=bundle.lock.lock_sha256,
                    manifest_sha256=existing_sha,
                    backend="local_dir",
                    location=str(tag_manifest_path),
                    lock=bundle.lock,
                    manifest=existing_manifest,
                )

        self._write_cas_blob(bundle.manifest.lock_file_sha256, bundle.lock_bytes)
        for art in bundle.manifest.artifacts:
            self._write_cas_blob(art.sha256, bundle.artifact_blobs[art.name])

        try:
            prior_digest_bytes = (
                digest_manifest_path.read_bytes() if digest_manifest_path.exists() else None
            )
        except OSError as exc:
            raise BaselineIOError(
                f"Failed reading existing digest manifest {digest_manifest_path}: {exc}"
            ) from exc

        _atomic_write_bytes(digest_manifest_path, bundle.manifest_bytes)
        try:
            _atomic_write_bytes(tag_manifest_path, bundle.manifest_bytes)
        except OSError:
            with contextlib.suppress(OSError):
                if prior_digest_bytes is None:
                    digest_manifest_path.unlink(missing_ok=True)
                else:
                    _atomic_write_bytes(digest_manifest_path, prior_digest_bytes)
            raise

        return BaselineSnapshot(
            tag=bundle.tag,
            lock_sha256=bundle.lock.lock_sha256,
            manifest_sha256=bundle.manifest_sha256,
            backend="local_dir",
            location=str(tag_manifest_path),
            lock=bundle.lock,
            manifest=bundle.manifest,
        )

    def pull(
        self,
        reference: str,
        dest_dir: Path,
        *,
        expected_lock_sha256: str | None = None,
    ) -> BaselineSnapshot:
        """Pull by tag or ``sha256:<hex>`` digest, verify hashes, and promote to ``dest_dir``."""
        if expected_lock_sha256 is not None:
            _validate_sha256_digest(expected_lock_sha256, field_name="expected_lock_sha256")

        effective_expected_lock: str | None
        if reference.startswith("sha256:"):
            manifest_path = self._digest_manifest_path(reference)
            expected_tag: str | None = None
            effective_expected_lock = expected_lock_sha256 or reference
        else:
            manifest_path = self._tag_manifest_path(reference)
            expected_tag = reference
            effective_expected_lock = expected_lock_sha256

        if not manifest_path.is_file():
            raise BaselineIOError(
                f"Baseline {reference!r} not found in local store {self.root_dir}"
            )
        try:
            manifest_bytes = manifest_path.read_bytes()
        except OSError as exc:
            raise BaselineIOError(
                f"Failed reading baseline manifest {manifest_path}: {exc}"
            ) from exc

        manifest = _parse_manifest_bytes(manifest_bytes, source=str(manifest_path))

        lock_blob_path = self._blob_path(manifest.lock_file_sha256)
        if not lock_blob_path.is_file():
            raise BaselineIOError(f"Missing lockfile blob {lock_blob_path} for {reference!r}")
        try:
            lock_bytes = lock_blob_path.read_bytes()
        except OSError as exc:
            raise BaselineIOError(f"Failed reading lockfile blob {lock_blob_path}: {exc}") from exc

        artifact_blobs: dict[str, bytes] = {}
        for art in manifest.artifacts:
            art_blob_path = self._blob_path(art.sha256)
            if not art_blob_path.is_file():
                raise BaselineIOError(
                    f"Missing artifact blob {art_blob_path} for {art.name!r}"
                )
            try:
                artifact_blobs[art.name] = art_blob_path.read_bytes()
            except OSError as exc:
                raise BaselineIOError(
                    f"Failed reading artifact blob {art_blob_path}: {exc}"
                ) from exc

        return _verify_and_promote_pull(
            Path(dest_dir),
            reference=reference,
            expected_tag=expected_tag,
            expected_lock_sha256=effective_expected_lock,
            manifest_bytes=manifest_bytes,
            lock_bytes=lock_bytes,
            artifact_blobs=artifact_blobs,
            backend_name="local_dir",
            location=str(manifest_path),
        )


def _github_asset_name(artifact_name: str) -> str:
    """Return a deterministic, collision-free flat release asset name for ``artifact_name``."""
    digest_prefix = sha256_bytes(artifact_name.encode("utf-8")).split(":", 1)[1][:12]
    leaf = artifact_name.rsplit("/", 1)[-1]
    safe_leaf = _SAFE_ASSET_CHARS_RE.sub("_", leaf).strip("._-") or "blob"
    return f"artifact--{digest_prefix}--{safe_leaf}"


def _is_github_already_exists_422(response: HttpResponse) -> bool:
    if response.status_code != 422:
        return False
    try:
        payload = json.loads(response.body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return False
    if not isinstance(payload, dict):
        return False
    errors = payload.get("errors")
    if isinstance(errors, list):
        for err in errors:
            if isinstance(err, dict) and err.get("code") == "already_exists":
                return True
    msg = str(payload.get("message", "")).lower()
    return "already_exists" in msg


class GitHubReleaseBackend:
    """GitHub Releases REST API immutable baseline store backend."""

    def __init__(
        self,
        repo_or_owner: str,
        repo: str | None = None,
        *,
        token: str | None = None,
        api_base_url: str = "https://api.github.com",
        upload_base_url: str | None = None,
        transport: TransportArg = None,
        timeout_s: float = 30.0,
    ) -> None:
        if repo is None:
            parts = repo_or_owner.split("/")
            if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
                raise BaselineIntegrityError(
                    f"GitHub repository must be '<owner>/<repo>', got {repo_or_owner!r}"
                )
            owner_name, repo_name = parts[0], parts[1]
        else:
            if not repo_or_owner.strip() or not repo.strip():
                raise BaselineIntegrityError(
                    f"Invalid GitHub owner/repo: {repo_or_owner!r}/{repo!r}"
                )
            owner_name, repo_name = repo_or_owner, repo

        if any(ch.isspace() for ch in owner_name + repo_name):
            raise BaselineIntegrityError(
                f"GitHub owner/repo must not contain whitespace: {owner_name!r}/{repo_name!r}"
            )

        self.owner = owner_name
        self.repo = repo_name
        self.full_repo = f"{owner_name}/{repo_name}"
        self._token = token
        self.api_base_url = api_base_url.rstrip("/")
        if upload_base_url is not None:
            self.upload_base_url = upload_base_url.rstrip("/")
        elif self.api_base_url == "https://api.github.com":
            self.upload_base_url = "https://uploads.github.com"
        else:
            self.upload_base_url = self.api_base_url
        self._transport = _resolve_transport(transport)
        self.timeout_s = timeout_s

    def _api_headers(self, *, accept: str = "application/vnd.github+json") -> dict[str, str]:
        headers = {
            "Accept": accept,
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "keelci",
        }
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        return headers

    def _get_release_by_tag(self, tag: str) -> dict[str, Any] | None:
        encoded_tag = urllib.parse.quote(tag, safe="")
        url = f"{self.api_base_url}/repos/{self.owner}/{self.repo}/releases/tags/{encoded_tag}"
        resp = _send_with_redirects(
            self._transport,
            HttpRequest(
                method="GET",
                url=url,
                headers=self._api_headers(),
                timeout_s=self.timeout_s,
            ),
        )
        if resp.status_code == 404:
            return None
        if resp.status_code != 200:
            raise BaselineIOError(
                f"GitHub release lookup failed for {self.full_repo}@{tag!r} "
                f"(HTTP {resp.status_code})"
            )
        parsed = _parse_strict_json_bytes(resp.body, source=f"GitHub release {tag!r}")
        if not isinstance(parsed, dict):
            raise BaselineIOError(
                f"Unexpected GitHub release payload type for {tag!r}: {type(parsed).__name__}"
            )
        return parsed

    def _download_asset(self, asset: Mapping[str, Any], *, asset_name: str) -> bytes:
        download_url = asset.get("url") or asset.get("browser_download_url")
        if not isinstance(download_url, str) or not download_url:
            raise BaselineIOError(f"GitHub release asset {asset_name!r} lacks a download URL")
        resp = _send_with_redirects(
            self._transport,
            HttpRequest(
                method="GET",
                url=download_url,
                headers=self._api_headers(accept="application/octet-stream"),
                timeout_s=self.timeout_s,
            ),
        )
        if resp.status_code != 200:
            raise BaselineIOError(
                f"Failed downloading GitHub release asset {asset_name!r} (HTTP {resp.status_code})"
            )
        return resp.body

    def _delete_asset(self, asset_id: int | str, *, asset_name: str) -> None:
        url = f"{self.api_base_url}/repos/{self.owner}/{self.repo}/releases/assets/{asset_id}"
        resp = self._transport.send(
            HttpRequest(
                method="DELETE",
                url=url,
                headers=self._api_headers(),
                timeout_s=self.timeout_s,
            )
        )
        if resp.status_code not in {200, 204}:
            raise BaselineIOError(
                f"Failed deleting existing GitHub asset {asset_name!r} (HTTP {resp.status_code})"
            )

    def _upload_asset(
        self,
        upload_base: str,
        asset_name: str,
        payload: bytes,
        *,
        content_type: str,
        overwrite: bool,
    ) -> None:
        sep = "&" if "?" in upload_base else "?"
        upload_url = f"{upload_base}{sep}name={urllib.parse.quote(asset_name, safe='')}"
        headers = self._api_headers()
        headers["Content-Type"] = content_type
        headers["Content-Length"] = str(len(payload))
        resp = self._transport.send(
            HttpRequest(
                method="POST",
                url=upload_url,
                headers=headers,
                body=payload,
                timeout_s=self.timeout_s,
            )
        )
        if resp.status_code in {200, 201}:
            return
        if _is_github_already_exists_422(resp) and not overwrite:
            raise BaselineIntegrityError(
                f"GitHub release asset {asset_name!r} already exists and overwrite=False"
            )
        raise BaselineIOError(
            f"GitHub release asset upload failed for {asset_name!r} (HTTP {resp.status_code})"
        )

    def exists(self, reference: str) -> bool:
        """Return True if ``reference`` exists as a GitHub Release with baseline metadata."""
        if reference.startswith("sha256:"):
            raise BaselineIntegrityError(
                "GitHubReleaseBackend.exists requires a release tag, not a raw sha256 digest"
            )
        try:
            _validate_tag_value(reference)
        except ValueError as exc:
            raise BaselineIntegrityError(str(exc)) from exc
        release = self._get_release_by_tag(reference)
        if release is None:
            return False
        assets = release.get("assets")
        if not isinstance(assets, list):
            return False
        names = {a.get("name") for a in assets if isinstance(a, dict)}
        return "baseline-manifest.json" in names and "harness.lock.yaml" in names

    def push(
        self,
        lock: HarnessLock | Path,
        tag: str,
        *,
        artifacts: Mapping[str, Path] | None = None,
        anchor_tag: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        overwrite: bool = False,
    ) -> BaselineSnapshot:
        """Create or update a GitHub Release for ``tag``, uploading manifest last."""
        bundle = _prepare_push_bundle(
            lock,
            tag,
            artifacts=artifacts,
            anchor_tag=anchor_tag,
            metadata=metadata,
        )

        release = self._get_release_by_tag(bundle.tag)
        if release is not None:
            assets_raw = release.get("assets")
            assets_by_name: dict[str, dict[str, Any]] = {
                str(a["name"]): a
                for a in (assets_raw if isinstance(assets_raw, list) else [])
                if isinstance(a, dict) and isinstance(a.get("name"), str)
            }
            if "baseline-manifest.json" in assets_by_name:
                existing_manifest_bytes = self._download_asset(
                    assets_by_name["baseline-manifest.json"],
                    asset_name="baseline-manifest.json",
                )
                existing_manifest = _parse_manifest_bytes(
                    existing_manifest_bytes,
                    source=f"{self.full_repo}@{bundle.tag}:baseline-manifest.json",
                )
                if not overwrite:
                    if not _manifests_match_bundle(existing_manifest, bundle.manifest):
                        raise BaselineIntegrityError(
                            f"GitHub release tag {bundle.tag!r} already exists with "
                            f"lock_sha256={existing_manifest.lock_sha256}; "
                            f"cannot overwrite with {bundle.manifest.lock_sha256}"
                        )
                    required_assets = {"harness.lock.yaml"} | {
                        _github_asset_name(a.name) for a in bundle.manifest.artifacts
                    }
                    if required_assets.issubset(assets_by_name):
                        existing_sha = sha256_canonical(existing_manifest.model_dump(mode="json"))
                        fallback_loc = (
                            f"{self.api_base_url}/repos/{self.full_repo}"
                            f"/releases/tags/{bundle.tag}"
                        )
                        return BaselineSnapshot(
                            tag=existing_manifest.tag,
                            lock_sha256=bundle.lock.lock_sha256,
                            manifest_sha256=existing_sha,
                            backend="github_release",
                            location=str(release.get("html_url") or fallback_loc),
                            lock=bundle.lock,
                            manifest=existing_manifest,
                        )
            elif assets_by_name and not overwrite:
                raise BaselineIntegrityError(
                    f"GitHub release tag {bundle.tag!r} already exists with existing assets "
                    "and overwrite=False"
                )
        else:
            create_url = f"{self.api_base_url}/repos/{self.owner}/{self.repo}/releases"
            create_body = json.dumps(
                {
                    "tag_name": bundle.tag,
                    "name": bundle.tag,
                    "draft": False,
                    "prerelease": False,
                }
            ).encode("utf-8")
            create_headers = self._api_headers()
            create_headers["Content-Type"] = "application/json"
            create_resp = self._transport.send(
                HttpRequest(
                    method="POST",
                    url=create_url,
                    headers=create_headers,
                    body=create_body,
                    timeout_s=self.timeout_s,
                )
            )
            if create_resp.status_code in {200, 201}:
                parsed_rel = _parse_strict_json_bytes(
                    create_resp.body, source=f"create release {bundle.tag!r}"
                )
                if not isinstance(parsed_rel, dict):
                    raise BaselineIOError("GitHub create release returned non-object JSON")
                release = parsed_rel
                assets_by_name = {}
            elif _is_github_already_exists_422(create_resp) and not overwrite:
                raise BaselineIntegrityError(
                    f"GitHub release tag {bundle.tag!r} already exists and overwrite=False"
                )
            else:
                raise BaselineIOError(
                    f"Failed creating GitHub release {self.full_repo}@{bundle.tag!r} "
                    f"(HTTP {create_resp.status_code})"
                )

        raw_upload_url = release.get("upload_url")
        if isinstance(raw_upload_url, str) and raw_upload_url:
            upload_base = _URI_TEMPLATE_SUFFIX_RE.sub("", raw_upload_url)
        else:
            release_id = release.get("id")
            if release_id is None:
                raise BaselineIOError("GitHub release payload missing both upload_url and id")
            upload_base = (
                f"{self.upload_base_url}/repos/{self.owner}/{self.repo}/releases/{release_id}/assets"
            )

        # Upload lockfile and artifacts first; upload baseline-manifest.json last as commit point.
        upload_plan: list[tuple[str, bytes, str]] = [
            ("harness.lock.yaml", bundle.lock_bytes, "application/x-yaml"),
        ]
        for art in bundle.manifest.artifacts:
            upload_plan.append(
                (
                    _github_asset_name(art.name),
                    bundle.artifact_blobs[art.name],
                    art.media_type,
                )
            )
        upload_plan.append(
            ("baseline-manifest.json", bundle.manifest_bytes, "application/json")
        )

        for asset_name, payload, content_type in upload_plan:
            if asset_name in assets_by_name:
                if not overwrite:
                    raise BaselineIntegrityError(
                        f"GitHub release asset {asset_name!r} already exists and overwrite=False"
                    )
                asset_id = assets_by_name[asset_name].get("id")
                if asset_id is None:
                    raise BaselineIOError(
                        f"Existing GitHub asset {asset_name!r} missing id for overwrite delete"
                    )
                self._delete_asset(asset_id, asset_name=asset_name)
            self._upload_asset(
                upload_base,
                asset_name,
                payload,
                content_type=content_type,
                overwrite=overwrite,
            )

        location = str(
            release.get("html_url")
            or f"{self.api_base_url}/repos/{self.full_repo}/releases/tags/{bundle.tag}"
        )
        return BaselineSnapshot(
            tag=bundle.tag,
            lock_sha256=bundle.lock.lock_sha256,
            manifest_sha256=bundle.manifest_sha256,
            backend="github_release",
            location=location,
            lock=bundle.lock,
            manifest=bundle.manifest,
        )

    def pull(
        self,
        reference: str,
        dest_dir: Path,
        *,
        expected_lock_sha256: str | None = None,
    ) -> BaselineSnapshot:
        """Pull GitHub Release assets for ``reference``, verify integrity, and promote."""
        if expected_lock_sha256 is not None:
            _validate_sha256_digest(expected_lock_sha256, field_name="expected_lock_sha256")
        if reference.startswith("sha256:"):
            raise BaselineIOError(
                "GitHubReleaseBackend.pull requires a release tag, not a raw sha256 digest"
            )
        try:
            _validate_tag_value(reference)
        except ValueError as exc:
            raise BaselineIntegrityError(str(exc)) from exc

        release = self._get_release_by_tag(reference)
        if release is None:
            raise BaselineIOError(f"GitHub release {self.full_repo}@{reference!r} not found")

        assets_raw = release.get("assets")
        if not isinstance(assets_raw, list):
            raise BaselineIOError(
                f"GitHub release {self.full_repo}@{reference!r} missing assets list"
            )
        assets_by_name: dict[str, dict[str, Any]] = {
            str(a["name"]): a
            for a in assets_raw
            if isinstance(a, dict) and isinstance(a.get("name"), str)
        }

        if "baseline-manifest.json" not in assets_by_name:
            raise BaselineIOError(
                f"GitHub release {self.full_repo}@{reference!r} missing 'baseline-manifest.json'"
            )
        if "harness.lock.yaml" not in assets_by_name:
            raise BaselineIOError(
                f"GitHub release {self.full_repo}@{reference!r} missing 'harness.lock.yaml'"
            )

        manifest_bytes = self._download_asset(
            assets_by_name["baseline-manifest.json"], asset_name="baseline-manifest.json"
        )
        manifest = _parse_manifest_bytes(
            manifest_bytes, source=f"{self.full_repo}@{reference}:baseline-manifest.json"
        )
        lock_bytes = self._download_asset(
            assets_by_name["harness.lock.yaml"], asset_name="harness.lock.yaml"
        )

        artifact_blobs: dict[str, bytes] = {}
        for art in manifest.artifacts:
            mapped_name = _github_asset_name(art.name)
            asset_obj = assets_by_name.get(mapped_name) or assets_by_name.get(art.name)
            if asset_obj is None:
                raise BaselineIOError(
                    f"GitHub release {self.full_repo}@{reference!r} missing asset for {art.name!r}"
                )
            artifact_blobs[art.name] = self._download_asset(asset_obj, asset_name=art.name)

        location = str(
            release.get("html_url")
            or f"{self.api_base_url}/repos/{self.full_repo}/releases/tags/{reference}"
        )
        return _verify_and_promote_pull(
            Path(dest_dir),
            reference=reference,
            expected_tag=reference,
            expected_lock_sha256=expected_lock_sha256,
            manifest_bytes=manifest_bytes,
            lock_bytes=lock_bytes,
            artifact_blobs=artifact_blobs,
            backend_name="github_release",
            location=location,
        )


def _parse_bearer_challenge(header_value: str) -> dict[str, str] | None:
    stripped = header_value.strip()
    if not stripped.lower().startswith("bearer "):
        return None
    params_str = stripped[7:]
    parsed: dict[str, str] = {}
    for match in _AUTH_PARAM_RE.finditer(params_str):
        key = match.group(1).lower()
        val = match.group(3) if match.group(3) is not None else match.group(2)
        parsed[key] = val
    return parsed if "realm" in parsed else None


class OCIGHCRBackend:
    """OCI Distribution Spec v2 / GHCR (``ghcr.io``) immutable baseline store backend."""

    def __init__(
        self,
        repository: str,
        *,
        registry: str = "ghcr.io",
        scheme: str = "https",
        token: str | None = None,
        username: str | None = None,
        transport: TransportArg = None,
        timeout_s: float = 30.0,
    ) -> None:
        clean_registry = registry.strip().strip("/")
        if not clean_registry or any(ch.isspace() for ch in clean_registry):
            raise BaselineIntegrityError(f"Invalid OCI registry: {registry!r}")
        if scheme not in {"https", "http"}:
            raise BaselineIntegrityError(f"OCI scheme must be 'https' or 'http', got {scheme!r}")

        repo_clean = repository.strip().strip("/")
        prefix = f"{clean_registry}/"
        if repo_clean.startswith(prefix):
            repo_clean = repo_clean[len(prefix) :]
        if (
            not repo_clean
            or any(ch.isspace() for ch in repo_clean)
            or ".." in repo_clean
            or "?" in repo_clean
            or "#" in repo_clean
        ):
            raise BaselineIntegrityError(f"Invalid OCI repository name: {repository!r}")

        self.registry = clean_registry
        self.repository = repo_clean
        self.scheme = scheme
        self.base_url = f"{scheme}://{clean_registry}"
        self._token = token
        self._username = username
        self._transport = _resolve_transport(transport)
        self.timeout_s = timeout_s
        self._cached_bearer_token: str | None = None

    def _exchange_bearer_token(self, challenge: dict[str, str]) -> str:
        realm = challenge["realm"]
        parts = urllib.parse.urlsplit(realm)
        if parts.scheme.lower() not in {"http", "https"}:
            raise BaselineIOError("Invalid OCI Bearer token realm URL")

        existing_qs = urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
        existing_keys = {k for k, _ in existing_qs}
        for key in ("service", "scope"):
            if key in challenge and challenge[key] and key not in existing_keys:
                existing_qs.append((key, challenge[key]))
        token_url = urllib.parse.urlunsplit(
            (
                parts.scheme,
                parts.netloc,
                parts.path,
                urllib.parse.urlencode(existing_qs),
                "",
            )
        )

        headers: dict[str, str] = {"Accept": "application/json", "User-Agent": "keelci"}
        if self._token is not None:
            user = self._username if self._username is not None else "oauth2"
            creds = base64.b64encode(f"{user}:{self._token}".encode()).decode("ascii")
            headers["Authorization"] = f"Basic {creds}"

        resp = _send_with_redirects(
            self._transport,
            HttpRequest(method="GET", url=token_url, headers=headers, timeout_s=self.timeout_s),
        )
        if resp.status_code != 200:
            raise BaselineIOError(
                f"OCI Bearer token exchange failed (HTTP {resp.status_code})"
            )
        try:
            payload = json.loads(resp.body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BaselineIOError(f"Invalid OCI token response JSON: {exc}") from exc
        if not isinstance(payload, dict):
            raise BaselineIOError("OCI token response must be a JSON object")
        tok = payload.get("token") or payload.get("access_token")
        if not isinstance(tok, str) or not tok:
            raise BaselineIOError("OCI token response missing 'token' / 'access_token'")
        return tok

    def _send_with_oci_auth(self, request: HttpRequest) -> HttpResponse:
        headers = dict(request.headers)
        if self._cached_bearer_token and "Authorization" not in {
            k.lower(): k for k in headers
        }:
            headers["Authorization"] = f"Bearer {self._cached_bearer_token}"

        initial_req = HttpRequest(
            method=request.method,
            url=request.url,
            headers=headers,
            body=request.body,
            timeout_s=request.timeout_s,
        )
        resp = _send_with_redirects(self._transport, initial_req)
        if resp.status_code != 401:
            return resp

        www_auth = resp.get_header("WWW-Authenticate")
        if www_auth is None:
            raise BaselineIOError(
                f"OCI registry authentication failed for {self.repository} (HTTP 401)"
            )
        challenge = _parse_bearer_challenge(www_auth)
        if challenge is None:
            raise BaselineIOError(
                f"OCI registry authentication failed for {self.repository} (HTTP 401)"
            )

        new_token = self._exchange_bearer_token(challenge)
        self._cached_bearer_token = new_token

        retry_headers = {
            k: v for k, v in request.headers.items() if k.lower() != "authorization"
        }
        retry_headers["Authorization"] = f"Bearer {new_token}"
        retry_req = HttpRequest(
            method=request.method,
            url=request.url,
            headers=retry_headers,
            body=request.body,
            timeout_s=request.timeout_s,
        )
        retry_resp = _send_with_redirects(self._transport, retry_req)
        if retry_resp.status_code in {401, 403}:
            raise BaselineIOError(
                "OCI registry authorization failed after token exchange "
                f"(HTTP {retry_resp.status_code})"
            )
        return retry_resp

    def _verify_header_digest(
        self, response: HttpResponse, expected_digest: str, *, what: str
    ) -> None:
        header_digest = response.get_header("Docker-Content-Digest")
        if header_digest is not None and header_digest.strip() != expected_digest:
            raise BaselineIntegrityError(
                f"OCI Docker-Content-Digest mismatch for {what}: "
                f"expected {expected_digest}, got {header_digest.strip()}"
            )

    def _ensure_blob_uploaded(self, payload: bytes, digest: str) -> None:
        encoded_digest = urllib.parse.quote(digest, safe=":")
        head_url = f"{self.base_url}/v2/{self.repository}/blobs/{encoded_digest}"
        head_resp = self._send_with_oci_auth(
            HttpRequest(method="HEAD", url=head_url, timeout_s=self.timeout_s)
        )
        if head_resp.status_code == 200:
            self._verify_header_digest(head_resp, digest, what=f"blob {digest}")
            return
        if head_resp.status_code != 404:
            raise BaselineIOError(
                f"OCI blob existence check failed for {digest} (HTTP {head_resp.status_code})"
            )

        init_url = (
            f"{self.base_url}/v2/{self.repository}/blobs/uploads/?digest={encoded_digest}"
        )
        post_resp = self._send_with_oci_auth(
            HttpRequest(
                method="POST",
                url=init_url,
                headers={
                    "Content-Type": "application/octet-stream",
                    "Content-Length": str(len(payload)),
                },
                body=payload,
                timeout_s=self.timeout_s,
            )
        )
        if post_resp.status_code == 201:
            self._verify_header_digest(post_resp, digest, what=f"blob {digest}")
            return
        if post_resp.status_code != 202:
            raise BaselineIOError(
                f"OCI blob upload initiation failed for {digest} (HTTP {post_resp.status_code})"
            )

        location = post_resp.get_header("Location")
        if not location:
            raise BaselineIOError(
                f"OCI registry returned 202 Accepted without Location header for {digest}"
            )
        resolved_loc = urllib.parse.urljoin(init_url, location)
        try:
            loc_parts = urllib.parse.urlsplit(resolved_loc)
            _ = loc_parts.port
        except ValueError as exc:
            raise BaselineIOError(
                f"OCI registry returned invalid Location URL for {digest}"
            ) from exc
        if loc_parts.scheme.lower() not in {"http", "https"}:
            raise BaselineIOError(
                f"OCI registry returned unsupported Location scheme for {digest}"
            )
        qs = urllib.parse.parse_qsl(loc_parts.query, keep_blank_values=True)
        if not any(k == "digest" for k, _ in qs):
            qs.append(("digest", digest))
        put_url = urllib.parse.urlunsplit(
            (
                loc_parts.scheme,
                loc_parts.netloc,
                loc_parts.path,
                urllib.parse.urlencode(qs),
                "",
            )
        )
        put_resp = self._send_with_oci_auth(
            HttpRequest(
                method="PUT",
                url=put_url,
                headers={
                    "Content-Type": "application/octet-stream",
                    "Content-Length": str(len(payload)),
                },
                body=payload,
                timeout_s=self.timeout_s,
            )
        )
        if put_resp.status_code not in {200, 201, 204}:
            raise BaselineIOError(
                f"OCI blob PUT upload failed for {digest} (HTTP {put_resp.status_code})"
            )
        self._verify_header_digest(put_resp, digest, what=f"blob {digest}")

    def _fetch_blob(self, digest: str, *, expected_size: int | None, what: str) -> bytes:
        _validate_sha256_digest(digest, field_name=f"{what}.digest")
        url = f"{self.base_url}/v2/{self.repository}/blobs/{urllib.parse.quote(digest, safe=':')}"
        resp = self._send_with_oci_auth(
            HttpRequest(method="GET", url=url, timeout_s=self.timeout_s)
        )
        if resp.status_code != 200:
            raise BaselineIOError(
                f"Failed fetching OCI blob {digest} for {what} (HTTP {resp.status_code})"
            )
        self._verify_header_digest(resp, digest, what=what)
        if expected_size is not None and len(resp.body) != expected_size:
            raise BaselineIntegrityError(
                f"OCI blob size mismatch for {what}: expected {expected_size}, got {len(resp.body)}"
            )
        actual_digest = sha256_bytes(resp.body)
        if actual_digest != digest:
            raise BaselineIntegrityError(
                f"OCI blob digest mismatch for {what}: expected {digest}, got {actual_digest}"
            )
        return resp.body

    def _manifest_url(self, reference: str) -> str:
        safe = ":" if reference.startswith("sha256:") else ""
        encoded_ref = urllib.parse.quote(reference, safe=safe)
        return f"{self.base_url}/v2/{self.repository}/manifests/{encoded_ref}"

    def exists(self, reference: str) -> bool:
        """Return True if ``reference`` (tag or ``sha256:<hex>``) exists in OCI repository."""
        if reference.startswith("sha256:"):
            _validate_sha256_digest(reference)
        else:
            try:
                _validate_tag_value(reference)
            except ValueError as exc:
                raise BaselineIntegrityError(str(exc)) from exc

        url = self._manifest_url(reference)
        resp = self._send_with_oci_auth(
            HttpRequest(
                method="HEAD",
                url=url,
                headers={
                    "Accept": f"{_OCI_MANIFEST_MEDIA_TYPE}, {_OCI_DOCKER_MANIFEST_MEDIA_TYPE}"
                },
                timeout_s=self.timeout_s,
            )
        )
        if resp.status_code == 200:
            return True
        if resp.status_code == 404:
            return False
        raise BaselineIOError(
            f"OCI manifest check failed for {reference!r} (HTTP {resp.status_code})"
        )

    def push(
        self,
        lock: HarnessLock | Path,
        tag: str,
        *,
        artifacts: Mapping[str, Path] | None = None,
        anchor_tag: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        overwrite: bool = False,
    ) -> BaselineSnapshot:
        """Push ``lock`` and ``artifacts`` as an OCI Image Spec v1.1 artifact manifest."""
        bundle = _prepare_push_bundle(
            lock,
            tag,
            artifacts=artifacts,
            anchor_tag=anchor_tag,
            metadata=metadata,
        )
        manifest_url = self._manifest_url(bundle.tag)

        # Check existing manifest for immutability / idempotency before uploading blobs.
        check_resp = self._send_with_oci_auth(
            HttpRequest(
                method="GET",
                url=manifest_url,
                headers={
                    "Accept": f"{_OCI_MANIFEST_MEDIA_TYPE}, {_OCI_DOCKER_MANIFEST_MEDIA_TYPE}"
                },
                timeout_s=self.timeout_s,
            )
        )
        if check_resp.status_code == 200:
            actual_existing_digest = sha256_bytes(check_resp.body)
            self._verify_header_digest(
                check_resp, actual_existing_digest, what=f"existing manifest {bundle.tag!r}"
            )
            existing_oci = _parse_strict_json_bytes(
                check_resp.body, source=f"OCI manifest {bundle.tag!r}"
            )
            if not isinstance(existing_oci, dict):
                raise BaselineIntegrityError(
                    f"Existing OCI manifest for {bundle.tag!r} is not a JSON object"
                )
            existing_layers = existing_oci.get("layers")
            manifest_layer_desc: dict[str, Any] | None = None
            if isinstance(existing_layers, list):
                for layer in existing_layers:
                    if (
                        isinstance(layer, dict)
                        and isinstance(layer.get("annotations"), dict)
                        and layer["annotations"].get("org.opencontainers.image.title")
                        == "baseline-manifest.json"
                    ):
                        manifest_layer_desc = layer
                        break

            if not overwrite:
                annotations = existing_oci.get("annotations")
                if (
                    isinstance(annotations, dict)
                    and isinstance(annotations.get("dev.keelci.lock_sha256"), str)
                    and annotations["dev.keelci.lock_sha256"] != bundle.lock.lock_sha256
                ):
                    raise BaselineIntegrityError(
                        f"OCI baseline tag {bundle.tag!r} already exists with "
                        f"lock_sha256={annotations['dev.keelci.lock_sha256']}; "
                        f"cannot overwrite with {bundle.lock.lock_sha256}"
                    )
                if manifest_layer_desc is None or not isinstance(
                    manifest_layer_desc.get("digest"), str
                ):
                    raise BaselineIntegrityError(
                        f"OCI tag {bundle.tag!r} already exists and overwrite=False"
                    )
                existing_m_bytes = self._fetch_blob(
                    manifest_layer_desc["digest"],
                    expected_size=manifest_layer_desc.get("size"),
                    what="baseline-manifest.json",
                )
                existing_manifest = _parse_manifest_bytes(
                    existing_m_bytes, source=f"OCI {bundle.tag}:baseline-manifest.json"
                )
                if not _manifests_match_bundle(existing_manifest, bundle.manifest):
                    raise BaselineIntegrityError(
                        f"OCI baseline tag {bundle.tag!r} already exists with a different bundle; "
                        "cannot overwrite when overwrite=False"
                    )
                existing_sha = sha256_canonical(existing_manifest.model_dump(mode="json"))
                return BaselineSnapshot(
                    tag=existing_manifest.tag,
                    lock_sha256=bundle.lock.lock_sha256,
                    manifest_sha256=existing_sha,
                    backend="oci_ghcr",
                    location=f"{self.registry}/{self.repository}@{actual_existing_digest}",
                    lock=bundle.lock,
                    manifest=existing_manifest,
                )
        elif check_resp.status_code != 404:
            raise BaselineIOError(
                f"OCI manifest lookup failed for {bundle.tag!r} (HTTP {check_resp.status_code})"
            )

        # Upload empty config blob + lock + artifacts + baseline-manifest.json layers.
        self._ensure_blob_uploaded(_OCI_EMPTY_CONFIG_BYTES, _OCI_EMPTY_CONFIG_DIGEST)

        layers: list[dict[str, Any]] = []
        lock_digest = bundle.manifest.lock_file_sha256
        self._ensure_blob_uploaded(bundle.lock_bytes, lock_digest)
        layers.append(
            {
                "mediaType": _KEELCI_LOCK_MEDIA_TYPE,
                "digest": lock_digest,
                "size": len(bundle.lock_bytes),
                "annotations": {"org.opencontainers.image.title": "harness.lock.yaml"},
            }
        )

        for art in bundle.manifest.artifacts:
            blob = bundle.artifact_blobs[art.name]
            self._ensure_blob_uploaded(blob, art.sha256)
            layers.append(
                {
                    "mediaType": art.media_type,
                    "digest": art.sha256,
                    "size": art.size_bytes,
                    "annotations": {"org.opencontainers.image.title": art.name},
                }
            )

        manifest_layer_digest = sha256_bytes(bundle.manifest_bytes)
        self._ensure_blob_uploaded(bundle.manifest_bytes, manifest_layer_digest)
        layers.append(
            {
                "mediaType": _KEELCI_MANIFEST_MEDIA_TYPE,
                "digest": manifest_layer_digest,
                "size": len(bundle.manifest_bytes),
                "annotations": {"org.opencontainers.image.title": "baseline-manifest.json"},
            }
        )

        oci_manifest: dict[str, Any] = {
            "schemaVersion": 2,
            "mediaType": _OCI_MANIFEST_MEDIA_TYPE,
            "artifactType": _KEELCI_ARTIFACT_TYPE,
            "config": {
                "mediaType": _OCI_EMPTY_CONFIG_MEDIA_TYPE,
                "digest": _OCI_EMPTY_CONFIG_DIGEST,
                "size": len(_OCI_EMPTY_CONFIG_BYTES),
            },
            "layers": layers,
            "annotations": {
                "org.opencontainers.image.ref.name": bundle.tag,
                "dev.keelci.lock_sha256": bundle.lock.lock_sha256,
                "dev.keelci.manifest_sha256": bundle.manifest_sha256,
            },
        }
        oci_manifest_bytes = json.dumps(
            oci_manifest, indent=2, sort_keys=True, allow_nan=False
        ).encode("utf-8")
        oci_manifest_digest = sha256_bytes(oci_manifest_bytes)

        put_resp = self._send_with_oci_auth(
            HttpRequest(
                method="PUT",
                url=manifest_url,
                headers={
                    "Content-Type": _OCI_MANIFEST_MEDIA_TYPE,
                    "Content-Length": str(len(oci_manifest_bytes)),
                },
                body=oci_manifest_bytes,
                timeout_s=self.timeout_s,
            )
        )
        if put_resp.status_code not in {200, 201}:
            raise BaselineIOError(
                f"OCI manifest push failed for {bundle.tag!r} (HTTP {put_resp.status_code})"
            )
        self._verify_header_digest(
            put_resp, oci_manifest_digest, what=f"manifest {bundle.tag!r}"
        )

        return BaselineSnapshot(
            tag=bundle.tag,
            lock_sha256=bundle.lock.lock_sha256,
            manifest_sha256=bundle.manifest_sha256,
            backend="oci_ghcr",
            location=f"{self.registry}/{self.repository}@{oci_manifest_digest}",
            lock=bundle.lock,
            manifest=bundle.manifest,
        )

    def pull(
        self,
        reference: str,
        dest_dir: Path,
        *,
        expected_lock_sha256: str | None = None,
    ) -> BaselineSnapshot:
        """Pull OCI manifest & blobs by tag or ``sha256:<hex>``, verify, and promote."""
        if expected_lock_sha256 is not None:
            _validate_sha256_digest(expected_lock_sha256, field_name="expected_lock_sha256")

        is_digest_ref = reference.startswith("sha256:")
        if is_digest_ref:
            _validate_sha256_digest(reference, field_name="reference")
            expected_tag: str | None = None
        else:
            try:
                _validate_tag_value(reference)
            except ValueError as exc:
                raise BaselineIntegrityError(str(exc)) from exc
            expected_tag = reference

        manifest_url = self._manifest_url(reference)
        resp = self._send_with_oci_auth(
            HttpRequest(
                method="GET",
                url=manifest_url,
                headers={
                    "Accept": f"{_OCI_MANIFEST_MEDIA_TYPE}, {_OCI_DOCKER_MANIFEST_MEDIA_TYPE}"
                },
                timeout_s=self.timeout_s,
            )
        )
        if resp.status_code != 200:
            raise BaselineIOError(
                f"OCI manifest pull failed for {reference!r} (HTTP {resp.status_code})"
            )

        actual_manifest_digest = sha256_bytes(resp.body)
        if is_digest_ref and actual_manifest_digest != reference:
            raise BaselineIntegrityError(
                f"OCI manifest digest mismatch: requested {reference}, got {actual_manifest_digest}"
            )
        self._verify_header_digest(resp, actual_manifest_digest, what=f"manifest {reference!r}")

        oci_manifest = _parse_strict_json_bytes(resp.body, source=f"OCI manifest {reference!r}")
        if not isinstance(oci_manifest, dict):
            raise BaselineIntegrityError("OCI manifest must be a JSON object")
        if oci_manifest.get("schemaVersion") != 2:
            raise BaselineIntegrityError(
                f"Unsupported OCI manifest schemaVersion: {oci_manifest.get('schemaVersion')!r}"
            )
        layers_raw = oci_manifest.get("layers")
        if not isinstance(layers_raw, list):
            raise BaselineIntegrityError("OCI manifest missing valid 'layers' array")

        layer_by_title: dict[str, dict[str, Any]] = {}
        for layer in layers_raw:
            if not isinstance(layer, dict):
                raise BaselineIntegrityError("OCI manifest layer entry must be an object")
            annotations = layer.get("annotations")
            if isinstance(annotations, dict) and isinstance(
                annotations.get("org.opencontainers.image.title"), str
            ):
                title = annotations["org.opencontainers.image.title"]
                layer_by_title[title] = layer

        for required_title in ("baseline-manifest.json", "harness.lock.yaml"):
            if required_title not in layer_by_title:
                raise BaselineIntegrityError(
                    f"OCI manifest for {reference!r} missing required layer {required_title!r}"
                )

        def _layer_digest_and_size(desc: dict[str, Any], name: str) -> tuple[str, int]:
            digest = desc.get("digest")
            size = desc.get("size")
            if not isinstance(digest, str):
                raise BaselineIntegrityError(f"OCI layer {name!r} missing string digest")
            _validate_sha256_digest(digest, field_name=f"{name}.digest")
            if isinstance(size, bool) or not isinstance(size, int) or size < 0:
                raise BaselineIntegrityError(f"OCI layer {name!r} has invalid size: {size!r}")
            return digest, size

        m_digest, m_size = _layer_digest_and_size(
            layer_by_title["baseline-manifest.json"], "baseline-manifest.json"
        )
        manifest_bytes = self._fetch_blob(
            m_digest, expected_size=m_size, what="baseline-manifest.json"
        )
        manifest = _parse_manifest_bytes(
            manifest_bytes, source=f"OCI {reference}:baseline-manifest.json"
        )

        lock_digest, lock_size = _layer_digest_and_size(
            layer_by_title["harness.lock.yaml"], "harness.lock.yaml"
        )
        lock_bytes = self._fetch_blob(
            lock_digest, expected_size=lock_size, what="harness.lock.yaml"
        )

        artifact_blobs: dict[str, bytes] = {}
        for art in manifest.artifacts:
            if art.name not in layer_by_title:
                raise BaselineIntegrityError(
                    f"OCI manifest for {reference!r} missing layer for artifact {art.name!r}"
                )
            art_digest, art_size = _layer_digest_and_size(layer_by_title[art.name], art.name)
            artifact_blobs[art.name] = self._fetch_blob(
                art_digest, expected_size=art_size, what=art.name
            )

        return _verify_and_promote_pull(
            Path(dest_dir),
            reference=reference,
            expected_tag=expected_tag,
            expected_lock_sha256=expected_lock_sha256,
            manifest_bytes=manifest_bytes,
            lock_bytes=lock_bytes,
            artifact_blobs=artifact_blobs,
            backend_name="oci_ghcr",
            location=f"{self.registry}/{self.repository}@{actual_manifest_digest}",
        )
