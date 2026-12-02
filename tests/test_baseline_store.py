"""100% offline tests for S1-03 immutable baseline store, HTTP transport, and CLI."""

from __future__ import annotations

import http.client
import io
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError
from typer.testing import CliRunner

from keelci.cli.main import app
from keelci.core import (
    DEFAULT_LOCAL_STORE_DIR,
    BaselineArtifact,
    BaselineIntegrityError,
    BaselineIOError,
    BaselineManifest,
    BaselineSnapshot,
    BaselineStoreBackend,
    BaselineStoreProtocol,
    GitHubReleaseBackend,
    HttpRequest,
    HttpResponse,
    HttpTransportProtocol,
    LocalDirBackend,
    OCIGHCRBackend,
    UrllibHttpTransport,
)
from keelci.core.baseline_store import (
    _atomic_promote_bundle,
    _redact_url_credentials,
)
from keelci.manifest.canonical import sha256_bytes, sha256_canonical
from keelci.manifest.lockfile import load_lock, save_lock
from keelci.manifest.schema import (
    EnvironmentSpec,
    HarnessLock,
    HarnessSpec,
    MCPAnnotations,
    ModelSpec,
    ScorerSpec,
    ToolContractHashes,
    ToolSpec,
)
from keelci.protocols import ExitCode

cli_runner = CliRunner()


def _make_sealed_lock(
    *,
    model_id: str = "qwen2.5-coder:32b",
    memory_mb: int = 8192,
) -> HarnessLock:
    return HarnessLock(
        model=ModelSpec(provider="ollama", model_id=model_id),
        harness=HarnessSpec(name="terminus-2", version="2.0.0"),
        tools=[
            ToolSpec(
                name="repo-search",
                transport="mcp-stdio",
                mcp_annotations=MCPAnnotations(readOnlyHint=True, destructiveHint=False),
                contract=ToolContractHashes(
                    wire_schema_sha256=sha256_canonical({"type": "object"}),
                    nl_desc_sha256=sha256_canonical("Search repository symbols"),
                ),
            )
        ],
        environment=EnvironmentSpec(
            docker_image="python:3.12-slim",
            cpus=4,
            memory_mb=memory_mb,
            network_mode="no-network",
        ),
        scorer=ScorerSpec(
            kind="oracle_test_suite",
            scorer_sha256=sha256_canonical("assert True\n"),
        ),
    ).seal()


def _write_sample_artifacts(root: Path) -> dict[str, Path]:
    root.mkdir(parents=True, exist_ok=True)
    traj = root / "trajectory.json"
    traj.write_text('{"schema_version": "ATIF-v1.8", "steps": []}\n', encoding="utf-8")
    res_a = root / "res_a.json"
    res_a.write_text('{"reward": 1.0, "suite": "a"}\n', encoding="utf-8")
    res_b = root / "res_b.json"
    res_b.write_text('{"reward": 0.5, "suite": "b"}\n', encoding="utf-8")
    return {
        "atif/trajectory.json": traj,
        "a/result.json": res_a,
        "b/result.json": res_b,
    }


def test_protocols_and_models_validation() -> None:
    local_backend = LocalDirBackend(DEFAULT_LOCAL_STORE_DIR)
    gh_backend = GitHubReleaseBackend("octo/repo", token="ghp_test")
    oci_backend = OCIGHCRBackend("octo/repo", token="ghp_test")
    transport = UrllibHttpTransport()

    assert isinstance(local_backend, BaselineStoreProtocol)
    assert isinstance(local_backend, BaselineStoreBackend)
    assert isinstance(gh_backend, BaselineStoreProtocol)
    assert isinstance(oci_backend, BaselineStoreProtocol)
    assert isinstance(transport, HttpTransportProtocol)

    valid_sha = sha256_bytes(b"hello")
    with pytest.raises(ValidationError):
        BaselineArtifact(name="a.json", sha256=valid_sha, size_bytes=5, extra_field=1)  # type: ignore[call-arg]

    for bad_name in [
        "",
        "../secret.txt",
        "a/../b.txt",
        "/abs/path.txt",
        "a\\b.txt",
        "bad\x00name.txt",
        "C:drive.txt",
        "harness.lock.yaml",
        "baseline-manifest.json",
    ]:
        with pytest.raises(ValidationError):
            BaselineArtifact(name=bad_name, sha256=valid_sha, size_bytes=5)

    for bad_tag in ["", "bad tag", "../evil", "/leading", ".hidden", "a\\b", "sha256:abcd"]:
        with pytest.raises(ValidationError):
            BaselineManifest(
                tag=bad_tag,
                lock_sha256=valid_sha,
                lock_file_sha256=valid_sha,
                created_at=datetime.now(UTC),
            )

    # Duplicate artifact names rejected
    art = BaselineArtifact(name="atif/trajectory.json", sha256=valid_sha, size_bytes=5)
    with pytest.raises(ValidationError):
        BaselineManifest(
            tag="releases/v1.0",
            lock_sha256=valid_sha,
            lock_file_sha256=valid_sha,
            created_at=datetime.now(UTC),
            artifacts=[art, art],
        )

    # Non-finite metadata rejected
    with pytest.raises(ValidationError):
        BaselineManifest(
            tag="v1.0-gold",
            lock_sha256=valid_sha,
            lock_file_sha256=valid_sha,
            created_at=datetime.now(UTC),
            metadata={"score": float("nan")},
        )
    with pytest.raises(ValidationError):
        BaselineManifest(
            tag="v1.0-gold",
            lock_sha256=valid_sha,
            lock_file_sha256=valid_sha,
            created_at=datetime.now(UTC),
            metadata={"score": float("inf")},
        )

    resp = HttpResponse(status_code=200, headers={"Docker-Content-Digest": valid_sha})
    assert resp.get_header("docker-content-digest") == valid_sha
    assert resp.get_header("missing", "fallback") == "fallback"


def test_urllib_transport_handles_http_errors_redirects_and_io_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[urllib.request.Request] = []

    class _FakeResp:
        def __init__(self, status: int, headers: dict[str, str], body: bytes) -> None:
            self.status = status
            self.headers = headers
            self._body = body

        def read(self) -> bytes:
            return self._body

        def getcode(self) -> int:
            return self.status

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def fake_urlopen_redirect(
        req: urllib.request.Request, timeout: float = 30.0
    ) -> _FakeResp:
        calls.append(req)
        if len(calls) == 1:
            return _FakeResp(
                302,
                {"Location": "https://objects.githubusercontent.com/blob/123"},
                b"",
            )
        return _FakeResp(200, {"Content-Type": "application/octet-stream"}, b"payload")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen_redirect)
    transport = UrllibHttpTransport()
    res = transport.send(
        HttpRequest(
            method="GET",
            url="https://api.github.com/repos/o/r/releases/assets/1",
            headers={
                "Authorization": "Bearer super_secret_tok",
                "Accept": "application/octet-stream",
            },
        )
    )
    assert res.status_code == 200
    assert res.body == b"payload"
    assert len(calls) == 2
    assert any(k.lower() == "authorization" for k in calls[0].headers)
    assert not any(k.lower() == "authorization" for k in calls[1].headers)

    # Same-origin redirect keeps Authorization
    calls.clear()

    def fake_urlopen_same_origin(
        req: urllib.request.Request, timeout: float = 30.0
    ) -> _FakeResp:
        calls.append(req)
        if len(calls) == 1:
            return _FakeResp(302, {"Location": "/v2/other"}, b"")
        return _FakeResp(200, {}, b"ok")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen_same_origin)
    res_same = transport.send(
        HttpRequest(
            method="GET",
            url="https://ghcr.io/v2/org/repo",
            headers={"Authorization": "Bearer keep_me"},
        )
    )
    assert res_same.status_code == 200
    assert any(k.lower() == "authorization" for k in calls[1].headers)

    # HTTPError returns HttpResponse instead of raising
    def fake_urlopen_401(req: urllib.request.Request, timeout: float = 30.0) -> Any:
        raise urllib.error.HTTPError(
            req.full_url,
            401,
            "Unauthorized",
            {"WWW-Authenticate": 'Bearer realm="https://ghcr.io/token"'},  # type: ignore[arg-type]
            io.BytesIO(b'{"errors":[{"code":"UNAUTHORIZED"}]}'),
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen_401)
    err_resp = transport.send(HttpRequest(method="GET", url="https://ghcr.io/v2/org/repo"))
    assert err_resp.status_code == 401
    assert err_resp.get_header("www-authenticate") is not None
    assert b"UNAUTHORIZED" in err_resp.body

    # Network errors map to BaselineIOError without leaking secrets
    for exc in (
        urllib.error.URLError("dns failure"),
        TimeoutError("timed out"),
        http.client.HTTPException("bad chunk"),
        OSError("connection reset"),
    ):
        def _raise(req: urllib.request.Request, timeout: float = 30.0, _e: Exception = exc) -> Any:
            raise _e

        monkeypatch.setattr(urllib.request, "urlopen", _raise)
        with pytest.raises(BaselineIOError) as exc_info:
            transport.send(
                HttpRequest(
                    method="GET",
                    url="https://user:secretpass@ghcr.io/v2/test?token=secret_query",
                    headers={"Authorization": "Bearer secret_header"},
                )
            )
        msg = str(exc_info.value)
        assert "secretpass" not in msg
        assert "secret_query" not in msg
        assert "secret_header" not in msg


def test_local_dir_backend_roundtrip_immutability_and_digest_pull(tmp_path: Path) -> None:
    store = LocalDirBackend(tmp_path / "store")
    lock = _make_sealed_lock()
    lock_file = tmp_path / "src" / "harness.lock.yaml"
    save_lock(lock, lock_file)
    artifacts = _write_sample_artifacts(tmp_path / "src_artifacts")

    assert not store.exists("releases/v1.0-gold")

    pushed = store.push(
        lock_file,
        "releases/v1.0-gold",
        artifacts=artifacts,
        anchor_tag="v1.0-gold",
        metadata={"suite": "harbor-core", "n_tasks": 12},
    )
    assert isinstance(pushed, BaselineSnapshot)
    assert pushed.backend == "local_dir"
    assert pushed.lock_sha256 == lock.lock_sha256
    assert store.exists("releases/v1.0-gold")
    assert store.exists(lock.lock_sha256)

    # Idempotent re-push of identical bundle succeeds
    repushed = store.push(
        lock_file, "releases/v1.0-gold", artifacts=artifacts, anchor_tag="v1.0-gold"
    )
    assert repushed.lock_sha256 == pushed.lock_sha256

    # Pull by tag
    dest_tag = tmp_path / "pulled_by_tag"
    pulled_tag = store.pull("releases/v1.0-gold", dest_tag, expected_lock_sha256=lock.lock_sha256)
    assert pulled_tag.lock.verify_integrity() is True
    assert pulled_tag.lock_path == dest_tag / "harness.lock.yaml"
    assert load_lock(dest_tag / "harness.lock.yaml").lock_sha256 == lock.lock_sha256
    assert (dest_tag / "atif/trajectory.json").read_bytes() == (
        artifacts["atif/trajectory.json"].read_bytes()
    )
    assert (dest_tag / "a/result.json").read_bytes() == artifacts["a/result.json"].read_bytes()
    assert (dest_tag / "b/result.json").read_bytes() == artifacts["b/result.json"].read_bytes()

    # Pull by sha256 digest
    dest_digest = tmp_path / "pulled_by_digest"
    pulled_digest = store.pull(lock.lock_sha256, dest_digest)
    assert pulled_digest.tag == "releases/v1.0-gold"
    assert pulled_digest.lock_sha256 == lock.lock_sha256

    # Conflict on different lock_sha256 with overwrite=False -> BaselineIntegrityError
    different_lock = _make_sealed_lock(memory_mb=16384)
    with pytest.raises(BaselineIntegrityError):
        store.push(different_lock, "releases/v1.0-gold", artifacts=artifacts, overwrite=False)

    # Overwrite=True replaces tag cleanly
    overwritten = store.push(
        different_lock,
        "releases/v1.0-gold",
        artifacts=artifacts,
        anchor_tag="v1.0-gold",
        overwrite=True,
    )
    assert overwritten.lock_sha256 == different_lock.lock_sha256

    # Unsealed lock on push rejected
    unsealed = HarnessLock(
        model=lock.model,
        harness=lock.harness,
        tools=lock.tools,
        environment=lock.environment,
        scorer=lock.scorer,
    )
    with pytest.raises(BaselineIntegrityError):
        store.push(unsealed, "v2.0")


def test_local_dir_backend_atomic_failure_and_tamper_detection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = LocalDirBackend(tmp_path / "store")
    lock = _make_sealed_lock()
    artifacts = _write_sample_artifacts(tmp_path / "src_artifacts")
    store.push(lock, "v1.0", artifacts=artifacts)

    # 1) Atomic push failure via os.replace OSError leaves tag absent and zero .tmp files
    real_replace = os.replace

    def fail_on_manifest_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        if "manifests" in str(dst):
            raise OSError("simulated disk full")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_on_manifest_replace)
    with pytest.raises(BaselineIOError):
        store.push(lock, "v1.1-fail", artifacts=artifacts)
    monkeypatch.setattr(os, "replace", real_replace)

    assert not store.exists("v1.1-fail")
    assert list((tmp_path / "store").rglob("*.tmp")) == []

    # 2) Atomic pull failure mid-promote (fail on 2nd file) restores pre-existing dest_dir untouched
    dest = tmp_path / "dest"
    dest.mkdir()
    preexisting_keep = dest / "keep.txt"
    preexisting_keep.write_text("original-keep", encoding="utf-8")
    preexisting_lock = dest / "harness.lock.yaml"
    preexisting_lock.write_text("original-lock", encoding="utf-8")

    replace_count = 0

    def fail_on_second_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        nonlocal replace_count
        replace_count += 1
        if replace_count == 2:
            raise OSError("simulated pull I/O error")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_on_second_replace)
    with pytest.raises(BaselineIOError):
        store.pull("v1.0", dest)
    monkeypatch.setattr(os, "replace", real_replace)

    assert preexisting_keep.read_text(encoding="utf-8") == "original-keep"
    assert preexisting_lock.read_text(encoding="utf-8") == "original-lock"
    assert list(dest.rglob("*.tmp")) == []

    # 3) expected_lock_sha256 mismatch -> BaselineIntegrityError, dest untouched
    clean_dest = tmp_path / "clean_dest"
    with pytest.raises(BaselineIntegrityError):
        store.pull("v1.0", clean_dest, expected_lock_sha256="sha256:" + "0" * 64)
    assert not (clean_dest / "harness.lock.yaml").exists()

    # 4) Missing baseline -> BaselineIOError
    with pytest.raises(BaselineIOError):
        store.pull("does-not-exist", clean_dest)

    # 5) Tamper stored lockfile blob -> BaselineIntegrityError, dest untouched
    manifest_file = next((tmp_path / "store" / "manifests").glob("*.json"))
    manifest_data = json.loads(manifest_file.read_text(encoding="utf-8"))
    lock_hex = manifest_data["lock_file_sha256"].split(":", 1)[1]
    lock_blob = tmp_path / "store" / "blobs" / "sha256" / lock_hex
    orig_lock_bytes = lock_blob.read_bytes()
    tampered_dict = yaml.safe_load(orig_lock_bytes.decode("utf-8"))
    tampered_dict["environment"]["memory_mb"] = 999999
    lock_blob.write_text(yaml.safe_dump(tampered_dict), encoding="utf-8")

    with pytest.raises(BaselineIntegrityError):
        store.pull("v1.0", clean_dest)
    assert not (clean_dest / "harness.lock.yaml").exists()

    # Restore lock blob, tamper manifest JSON with NaN -> BaselineIntegrityError
    lock_blob.write_bytes(orig_lock_bytes)
    orig_manifest_bytes = manifest_file.read_bytes()
    manifest_file.write_text('{"tag": "v1.0", "bad": NaN}', encoding="utf-8")
    with pytest.raises(BaselineIntegrityError):
        store.pull("v1.0", clean_dest)

    # Restore manifest, tamper artifact blob -> BaselineIntegrityError
    manifest_file.write_bytes(orig_manifest_bytes)
    art_hex = manifest_data["artifacts"][0]["sha256"].split(":", 1)[1]
    (tmp_path / "store" / "blobs" / "sha256" / art_hex).write_bytes(b"corrupted")
    with pytest.raises(BaselineIntegrityError):
        store.pull("v1.0", clean_dest)
    assert not (clean_dest / "harness.lock.yaml").exists()


class _FakeGitHubServer:
    """In-memory GitHub Releases REST API v3 simulator."""

    def __init__(self, *, expected_token: str = "ghp_secret_tok") -> None:
        self.expected_token = expected_token
        self.releases: dict[str, dict[str, Any]] = {}
        self.assets_by_id: dict[int, dict[str, Any]] = {}
        self.next_release_id = 100
        self.next_asset_id = 1000
        self.requests: list[HttpRequest] = []
        self.upload_order: list[str] = []
        self.redirect_headers_seen: list[dict[str, str]] = []
        self.force_status: int | None = None
        self.force_422_already_exists: bool = False

    def __call__(self, request: HttpRequest) -> HttpResponse:
        self.requests.append(request)
        if self.force_status is not None:
            return HttpResponse(status_code=self.force_status, body=b'{"message": "forced"}')

        parsed = urllib.parse.urlsplit(request.url)

        # Cross-origin CDN blob download target
        if parsed.netloc == "objects.githubusercontent.com":
            self.redirect_headers_seen.append(dict(request.headers))
            asset_id = int(parsed.path.rsplit("/", 1)[-1])
            asset = self.assets_by_id.get(asset_id)
            if asset is None:
                return HttpResponse(status_code=404)
            return HttpResponse(status_code=200, body=asset["data"])

        if request.headers.get("Authorization") != f"Bearer {self.expected_token}":
            return HttpResponse(status_code=401, body=b'{"message": "Bad credentials"}')

        # Upload endpoint
        if parsed.netloc == "uploads.github.com":
            parts = [p for p in parsed.path.split("/") if p]
            # repos/{owner}/{repo}/releases/{id}/assets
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
            asset_rec = {
                "id": asset_id,
                "name": asset_name,
                "url": f"https://api.github.com/repos/octo/repo/releases/assets/{asset_id}",
                "browser_download_url": f"https://objects.githubusercontent.com/assets/{asset_id}",
                "size": len(request.body or b""),
                "data": request.body or b"",
            }
            self.assets_by_id[asset_id] = asset_rec
            release["assets"].append(
                {k: v for k, v in asset_rec.items() if k != "data"}
            )
            self.upload_order.append(asset_name)
            asset_meta = {k: v for k, v in asset_rec.items() if k != "data"}
            return HttpResponse(
                status_code=201,
                body=json.dumps(asset_meta).encode("utf-8"),
            )

        # API endpoints
        path = parsed.path
        if request.method == "GET" and "/releases/tags/" in path:
            tag = urllib.parse.unquote(path.split("/releases/tags/", 1)[1])
            rel = self.releases.get(tag)
            if rel is None:
                return HttpResponse(status_code=404, body=b'{"message": "Not Found"}')
            return HttpResponse(status_code=200, body=json.dumps(rel).encode("utf-8"))

        if request.method == "POST" and path.endswith("/releases"):
            if self.force_422_already_exists:
                return HttpResponse(
                    status_code=422,
                    body=b'{"message":"Validation Failed","errors":[{"code":"already_exists"}]}',
                )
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
                "html_url": f"https://github.com/octo/repo/releases/tag/{tag}",
                "upload_url": (
                    f"https://uploads.github.com/repos/octo/repo/releases/{rel_id}/assets"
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
            if asset_id not in self.assets_by_id:
                return HttpResponse(status_code=404)
            return HttpResponse(
                status_code=302,
                headers={"Location": f"https://objects.githubusercontent.com/assets/{asset_id}"},
            )

        if request.method == "DELETE" and "/releases/assets/" in path:
            asset_id = int(path.rsplit("/", 1)[-1])
            self.assets_by_id.pop(asset_id, None)
            for rel in self.releases.values():
                rel["assets"] = [a for a in rel["assets"] if a["id"] != asset_id]
            return HttpResponse(status_code=204)

        return HttpResponse(status_code=404)


def test_github_release_backend_push_pull_redirects_and_errors(tmp_path: Path) -> None:
    server = _FakeGitHubServer(expected_token="ghp_secret_tok")
    backend = GitHubReleaseBackend("octo", "repo", token="ghp_secret_tok", transport=server)
    lock = _make_sealed_lock()
    artifacts = _write_sample_artifacts(tmp_path / "src_artifacts")

    assert not backend.exists("v1.0-gold")

    snap = backend.push(lock, "v1.0-gold", artifacts=artifacts, anchor_tag="v1.0-gold")
    assert snap.backend == "github_release"
    assert backend.exists("v1.0-gold")
    # Manifest uploaded LAST; colliding basenames (a/result.json, b/result.json) stay distinct
    assert server.upload_order[0] == "harness.lock.yaml"
    assert server.upload_order[-1] == "baseline-manifest.json"
    assert len(set(server.upload_order)) == 5

    # Idempotent re-push succeeds
    snap_idem = backend.push(lock, "v1.0-gold", artifacts=artifacts, anchor_tag="v1.0-gold")
    assert snap_idem.lock_sha256 == lock.lock_sha256

    # Pull with 302 cross-origin redirect strips Authorization
    dest = tmp_path / "gh_pulled"
    pulled = backend.pull("v1.0-gold", dest, expected_lock_sha256=lock.lock_sha256)
    assert pulled.lock.verify_integrity() is True
    assert (dest / "a/result.json").read_bytes() == artifacts["a/result.json"].read_bytes()
    assert (dest / "b/result.json").read_bytes() == artifacts["b/result.json"].read_bytes()
    assert server.redirect_headers_seen
    assert all(
        "authorization" not in {k.lower() for k in h} for h in server.redirect_headers_seen
    )

    # Conflict with overwrite=False -> BaselineIntegrityError
    lock2 = _make_sealed_lock(memory_mb=32768)
    with pytest.raises(BaselineIntegrityError):
        backend.push(lock2, "v1.0-gold", artifacts=artifacts, overwrite=False)

    # overwrite=True deletes existing assets and replaces release
    server.upload_order.clear()
    snap2 = backend.push(
        lock2, "v1.0-gold", artifacts=artifacts, anchor_tag="v1.0-gold", overwrite=True
    )
    assert snap2.lock_sha256 == lock2.lock_sha256
    assert server.upload_order[-1] == "baseline-manifest.json"
    assert any(r.method == "DELETE" for r in server.requests)

    # 422 already_exists on create release when overwrite=False -> BaselineIntegrityError
    server.force_422_already_exists = True
    with pytest.raises(BaselineIntegrityError):
        backend.push(lock2, "v9.9-race", overwrite=False)
    server.force_422_already_exists = False

    # Missing tag -> BaselineIOError
    with pytest.raises(BaselineIOError):
        backend.pull("missing-tag", tmp_path / "missing")

    # 401 / 403 / 500 -> BaselineIOError without token leakage
    for status in (401, 403, 500):
        server.force_status = status
        with pytest.raises(BaselineIOError) as exc_info:
            backend.pull("v1.0-gold", tmp_path / "err")
        assert "ghp_secret_tok" not in str(exc_info.value)
    server.force_status = None

    # Tampered asset bytes returned by server -> BaselineIntegrityError
    for asset in server.assets_by_id.values():
        if asset["name"] == "harness.lock.yaml":
            asset["data"] = b"model:\n  provider: tampered\n"
    tamper_dest = tmp_path / "tamper_gh"
    with pytest.raises(BaselineIntegrityError):
        backend.pull("v1.0-gold", tamper_dest)
    assert not (tamper_dest / "harness.lock.yaml").exists()


class _FakeOCIServer:
    """In-memory OCI Distribution Spec v2 + GHCR Bearer token simulator."""

    def __init__(
        self,
        *,
        expected_pat: str = "ghp_oci_pat",
        two_step_upload: bool = True,
    ) -> None:
        self.expected_pat = expected_pat
        self.two_step_upload = two_step_upload
        self.issued_token = "oci_ephemeral_bearer_tok"
        self.blobs: dict[str, bytes] = {}
        self.manifests: dict[str, bytes] = {}  # key: tag or sha256
        self.sessions: dict[str, str] = {}
        self.next_session = 1
        self.token_exchanges = 0
        self.uploaded_digests: list[str] = []
        self.omitted_location_on_202 = False
        self.reject_after_token = False
        self.force_status: int | None = None

    def __call__(self, request: HttpRequest) -> HttpResponse:
        if self.force_status is not None:
            return HttpResponse(status_code=self.force_status)

        parsed = urllib.parse.urlsplit(request.url)
        path = parsed.path

        # Bearer token exchange endpoint
        if path == "/token":
            self.token_exchanges += 1
            auth = request.headers.get("Authorization", "")
            if not auth.startswith("Basic "):
                return HttpResponse(status_code=401)
            return HttpResponse(
                status_code=200,
                body=json.dumps({"token": self.issued_token}).encode("utf-8"),
            )

        # Require Bearer token on /v2/
        if request.headers.get("Authorization") != f"Bearer {self.issued_token}":
            return HttpResponse(
                status_code=401,
                headers={
                    "WWW-Authenticate": (
                        'Bearer realm="https://ghcr.io/token",'
                        'service="ghcr.io",'
                        'scope="repository:octo/baselines:pull,push"'
                    )
                },
            )
        if self.reject_after_token:
            return HttpResponse(status_code=403)

        # Blob HEAD/GET
        if "/blobs/" in path and "/blobs/uploads/" not in path:
            digest = urllib.parse.unquote(path.rsplit("/blobs/", 1)[1])
            data = self.blobs.get(digest)
            if data is None:
                return HttpResponse(status_code=404)
            return HttpResponse(
                status_code=200,
                headers={
                    "Docker-Content-Digest": digest,
                    "Content-Length": str(len(data)),
                },
                body=b"" if request.method == "HEAD" else data,
            )

        # Blob upload initiate (POST)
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
            headers = {} if self.omitted_location_on_202 else {
                "Location": f"/v2/octo/baselines/blobs/uploads/{session_id}"
            }
            return HttpResponse(status_code=202, headers=headers)

        # Blob upload complete (PUT)
        if request.method == "PUT" and "/blobs/uploads/" in path:
            qs = urllib.parse.parse_qs(parsed.query)
            digest = qs["digest"][0]
            body = request.body or b""
            self.blobs[digest] = body
            self.uploaded_digests.append(digest)
            return HttpResponse(status_code=201, headers={"Docker-Content-Digest": digest})

        # Manifest HEAD / GET / PUT
        if "/manifests/" in path:
            ref = urllib.parse.unquote(path.rsplit("/manifests/", 1)[1])
            if request.method == "PUT":
                body = request.body or b""
                digest = sha256_bytes(body)
                self.manifests[ref] = body
                self.manifests[digest] = body
                return HttpResponse(status_code=201, headers={"Docker-Content-Digest": digest})
            m_bytes = self.manifests.get(ref)
            if m_bytes is None:
                return HttpResponse(status_code=404)
            digest = sha256_bytes(m_bytes)
            return HttpResponse(
                status_code=200,
                headers={"Docker-Content-Digest": digest},
                body=b"" if request.method == "HEAD" else m_bytes,
            )

        return HttpResponse(status_code=404)


def test_oci_ghcr_backend_bearer_dedup_monolithic_and_two_step(tmp_path: Path) -> None:
    # 1) Two-step upload + Bearer token exchange + deduplication
    server = _FakeOCIServer(two_step_upload=True)
    backend = OCIGHCRBackend("ghcr.io/octo/baselines", token="ghp_oci_pat", transport=server)
    lock = _make_sealed_lock()
    artifacts = _write_sample_artifacts(tmp_path / "src_artifacts")

    assert not backend.exists("v1.0-gold")
    snap = backend.push(lock, "v1.0-gold", artifacts=artifacts)
    assert snap.backend == "oci_ghcr"
    assert server.token_exchanges == 1
    assert backend.exists("v1.0-gold")

    # Second push with new tag reuses lock/artifact blobs via HEAD dedup (only new manifest blob)
    server.uploaded_digests.clear()
    snap_v2 = backend.push(lock, "v1.0-mirror", artifacts=artifacts)
    assert len(server.uploaded_digests) == 1
    assert snap.manifest.lock_file_sha256 not in server.uploaded_digests
    for art in snap.manifest.artifacts:
        assert art.sha256 not in server.uploaded_digests

    manifest_digest = snap.location.split("@", 1)[1]
    assert backend.exists(manifest_digest)

    # Pull by tag and by sha256:<digest>
    dest_tag = tmp_path / "oci_tag"
    pulled_tag = backend.pull("v1.0-gold", dest_tag, expected_lock_sha256=lock.lock_sha256)
    assert pulled_tag.lock.verify_integrity() is True
    assert (dest_tag / "atif/trajectory.json").read_bytes() == (
        artifacts["atif/trajectory.json"].read_bytes()
    )

    dest_dig = tmp_path / "oci_dig"
    pulled_dig = backend.pull(manifest_digest, dest_dig)
    assert pulled_dig.lock_sha256 == snap_v2.lock_sha256

    # Immutability conflict on overwrite=False
    lock2 = _make_sealed_lock(memory_mb=16384)
    with pytest.raises(BaselineIntegrityError):
        backend.push(lock2, "v1.0-gold", artifacts=artifacts, overwrite=False)

    # overwrite=True succeeds
    snap_overwritten = backend.push(lock2, "v1.0-mirror", artifacts=artifacts, overwrite=True)
    assert snap_overwritten.lock_sha256 == lock2.lock_sha256

    # Monolithic 201 upload path
    mono_server = _FakeOCIServer(two_step_upload=False)
    mono_backend = OCIGHCRBackend("octo/baselines", token="ghp_oci_pat", transport=mono_server)
    snap_mono = mono_backend.push(lock2, "v2.0-mono", artifacts=artifacts)
    assert snap_mono.lock_sha256 == lock2.lock_sha256
    assert len(mono_server.uploaded_digests) > 0

    # Tampered manifest bytes under digest reference -> BaselineIntegrityError
    server.manifests[manifest_digest] = b'{"schemaVersion": 2, "tampered": true}'
    with pytest.raises(BaselineIntegrityError):
        backend.pull(manifest_digest, tmp_path / "bad_manifest")

    # Corrupt blob bytes -> BaselineIntegrityError
    tag_manifest = json.loads(server.manifests["v1.0-gold"].decode("utf-8"))
    lock_layer_digest = tag_manifest["layers"][0]["digest"]
    server.blobs[lock_layer_digest] = b"corrupted-lock-bytes"
    with pytest.raises(BaselineIntegrityError):
        backend.pull("v1.0-gold", tmp_path / "bad_blob")

    # Missing manifest -> BaselineIOError
    with pytest.raises(BaselineIOError):
        backend.pull("nonexistent", tmp_path / "missing")

    # 202 without Location -> BaselineIOError
    bad_loc_server = _FakeOCIServer(two_step_upload=True)
    bad_loc_server.omitted_location_on_202 = True
    bad_loc_backend = OCIGHCRBackend(
        "octo/baselines", token="ghp_oci_pat", transport=bad_loc_server
    )
    with pytest.raises(BaselineIOError):
        bad_loc_backend.push(lock, "v1.0")

    # 403 after token exchange -> BaselineIOError
    server.reject_after_token = True
    with pytest.raises(BaselineIOError):
        backend.pull("v1.0-gold", tmp_path / "forbidden")


def test_cli_baseline_push_pull_and_regression(tmp_path: Path) -> None:
    lock = _make_sealed_lock()
    lock_file = tmp_path / "harness.lock.yaml"
    save_lock(lock, lock_file)
    artifacts = _write_sample_artifacts(tmp_path / "art")
    store_dir = tmp_path / "store"
    dest_dir = tmp_path / "pulled"

    # Push with --json -> pure JSON on stdout, exit 0
    push_res = cli_runner.invoke(
        app,
        [
            "baseline",
            "push",
            str(lock_file),
            "--tag",
            "v1.0-gold",
            "--backend",
            "local",
            "--store-dir",
            str(store_dir),
            "--artifact",
            f"atif/trajectory.json={artifacts['atif/trajectory.json']}",
            "--anchor-tag",
            "v1.0-gold",
            "--json",
        ],
    )
    assert push_res.exit_code == 0, push_res.output
    assert push_res.stderr == ""
    push_payload = json.loads(push_res.stdout)
    assert push_payload["tag"] == "v1.0-gold"
    assert push_payload["lock_sha256"] == lock.lock_sha256

    # Pull with --json -> pure JSON on stdout, exit 0
    pull_res = cli_runner.invoke(
        app,
        [
            "baseline",
            "pull",
            "v1.0-gold",
            str(dest_dir),
            "--backend",
            "local",
            "--store-dir",
            str(store_dir),
            "--expected-sha256",
            lock.lock_sha256,
            "--json",
        ],
    )
    assert pull_res.exit_code == 0, pull_res.output
    assert pull_res.stderr == ""
    pull_payload = json.loads(pull_res.stdout)
    assert pull_payload["lock_sha256"] == lock.lock_sha256
    assert (dest_dir / "atif/trajectory.json").read_bytes() == (
        artifacts["atif/trajectory.json"].read_bytes()
    )

    # Expected sha256 mismatch -> ExitCode.USAGE_CONFIG (2), stdout pure empty with --json
    bad_sha_res = cli_runner.invoke(
        app,
        [
            "baseline",
            "pull",
            "v1.0-gold",
            str(tmp_path / "bad_dest"),
            "--backend",
            "local",
            "--store-dir",
            str(store_dir),
            "--expected-sha256",
            "sha256:" + "0" * 64,
            "--json",
        ],
    )
    assert bad_sha_res.exit_code == int(ExitCode.USAGE_CONFIG)
    assert bad_sha_res.stdout == ""
    assert "Traceback" not in bad_sha_res.output
    assert "mismatch" in bad_sha_res.stderr.lower()

    # Missing baseline -> ExitCode.INFRA_ERROR (5), stdout pure empty with --json
    missing_res = cli_runner.invoke(
        app,
        [
            "baseline",
            "pull",
            "no-such-tag",
            str(tmp_path / "missing_dest"),
            "--backend",
            "local",
            "--store-dir",
            str(store_dir),
            "--json",
        ],
    )
    assert missing_res.exit_code == int(ExitCode.INFRA_ERROR)
    assert missing_res.stdout == ""
    assert "Traceback" not in missing_res.output
    assert "not found" in missing_res.stderr.lower()

    # Tampered lockfile push -> ExitCode.USAGE_CONFIG (2)
    tampered_lock_file = tmp_path / "tampered.lock.yaml"
    tampered_data = yaml.safe_load(lock_file.read_text(encoding="utf-8"))
    tampered_data["environment"]["memory_mb"] = 1024
    tampered_lock_file.write_text(yaml.safe_dump(tampered_data), encoding="utf-8")
    tamper_push_res = cli_runner.invoke(
        app,
        [
            "baseline",
            "push",
            str(tampered_lock_file),
            "--tag",
            "v1.1-bad",
            "--store-dir",
            str(store_dir),
            "--json",
        ],
    )
    assert tamper_push_res.exit_code == int(ExitCode.USAGE_CONFIG)
    assert tamper_push_res.stdout == ""

    # Regression checks: version, lock, diff remain intact
    ver_res = cli_runner.invoke(app, ["version"])
    assert ver_res.exit_code == 0
    assert "keelci" in ver_res.stdout.lower()

    lock_out = tmp_path / "reg.lock.yaml"
    reg_lock = cli_runner.invoke(
        app, ["lock", "--output", str(lock_out), "--model", "ollama/qwen2.5:7b"]
    )
    assert reg_lock.exit_code == 0
    reg_diff = cli_runner.invoke(app, ["diff", str(lock_out), str(lock_out), "--json"])
    assert reg_diff.exit_code == 0
    assert json.loads(reg_diff.stdout)["recommended_exit_code"] == 0


def test_atomic_promote_bundle_rollback_on_read_bytes_permission_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dest = tmp_path / "dest"
    dest.mkdir()
    file_a = dest / "a.txt"
    file_b = dest / "b.txt"
    file_a.write_bytes(b"old-a")
    file_b.write_bytes(b"old-b")

    real_read_bytes = Path.read_bytes

    def fail_on_b_read(self: Path) -> bytes:
        if self == file_b:
            raise PermissionError("simulated unreadable b.txt")
        return real_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", fail_on_b_read)
    with pytest.raises(BaselineIOError):
        _atomic_promote_bundle(dest, {"a.txt": b"new-a", "b.txt": b"new-b"})
    monkeypatch.setattr(Path, "read_bytes", real_read_bytes)

    assert file_a.read_bytes() == b"old-a"
    assert file_b.read_bytes() == b"old-b"
    assert list(dest.rglob("*.tmp")) == []

    # Also verify rollback unlinks newly created 1st file on 2nd-file read_bytes error
    dest2 = tmp_path / "dest2"
    dest2.mkdir()
    fresh_a = dest2 / "a.txt"
    existing_b = dest2 / "b.txt"
    existing_b.write_bytes(b"keep-b")

    def fail_on_existing_b(self: Path) -> bytes:
        if self == existing_b:
            raise PermissionError("simulated unreadable existing_b")
        return real_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", fail_on_existing_b)
    with pytest.raises(BaselineIOError):
        _atomic_promote_bundle(dest2, {"a.txt": b"new-a", "b.txt": b"new-b"})
    monkeypatch.setattr(Path, "read_bytes", real_read_bytes)

    assert not fresh_a.exists()
    assert existing_b.read_bytes() == b"keep-b"
    assert list(dest2.rglob("*.tmp")) == []


def test_redact_url_and_transport_malformed_port(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bad_url = "https://user:supersecret@ghcr.io:badport/v2/test?token=toksecret"
    assert _redact_url_credentials(bad_url) == "<invalid-url>"
    assert _redact_url_credentials("https://user:secret@ghcr.io:99999/v2") == "<invalid-url>"

    def fail_urlopen(req: urllib.request.Request, timeout: float = 30.0) -> Any:
        raise urllib.error.URLError("boom")

    monkeypatch.setattr(urllib.request, "urlopen", fail_urlopen)
    transport = UrllibHttpTransport()
    with pytest.raises(BaselineIOError) as exc_info:
        transport.send(HttpRequest(method="GET", url=bad_url))
    msg = str(exc_info.value)
    assert "<invalid-url>" in msg
    assert "supersecret" not in msg
    assert "toksecret" not in msg


def test_local_dir_push_failure_rolls_back_by_digest_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = LocalDirBackend(tmp_path / "store")
    fresh_lock = _make_sealed_lock(memory_mb=24576)
    real_replace = os.replace

    def fail_on_manifest_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        if "manifests" in str(dst):
            raise OSError("simulated disk full on manifests")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_on_manifest_replace)
    with pytest.raises(BaselineIOError):
        store.push(fresh_lock, "v_fail")
    monkeypatch.setattr(os, "replace", real_replace)

    assert not store.exists("v_fail")
    assert not store.exists(fresh_lock.lock_sha256)
    assert list((tmp_path / "store").rglob("*.tmp")) == []

    # When by-digest already existed from an earlier tag, failed push restores prior bytes
    store.push(fresh_lock, "v_orig")
    digest_path = store._digest_manifest_path(fresh_lock.lock_sha256)
    orig_digest_bytes = digest_path.read_bytes()

    monkeypatch.setattr(os, "replace", fail_on_manifest_replace)
    with pytest.raises(BaselineIOError):
        store.push(fresh_lock, "v_second_fail")
    monkeypatch.setattr(os, "replace", real_replace)

    assert not store.exists("v_second_fail")
    assert store.exists(fresh_lock.lock_sha256)
    assert digest_path.read_bytes() == orig_digest_bytes


def test_oci_relative_202_location_colon_tag_and_token_redirect(tmp_path: Path) -> None:
    put_urls: list[str] = []
    manifest_paths_seen: list[str] = []
    token_headers_seen: list[tuple[str, dict[str, str]]] = []

    class _RelativeAndRedirectOCIServer(_FakeOCIServer):
        def __call__(self, request: HttpRequest) -> HttpResponse:
            parsed = urllib.parse.urlsplit(request.url)
            if parsed.path == "/token":
                token_headers_seen.append((request.url, dict(request.headers)))
                return HttpResponse(
                    status_code=302,
                    headers={"Location": "https://auth.example.com/oauth/token"},
                )
            if parsed.netloc == "auth.example.com" and parsed.path == "/oauth/token":
                token_headers_seen.append((request.url, dict(request.headers)))
                return HttpResponse(
                    status_code=200,
                    body=json.dumps({"token": self.issued_token}).encode("utf-8"),
                )
            if request.method == "PUT" and "/blobs/uploads/" in parsed.path:
                put_urls.append(request.url)
            if request.method == "PUT" and parsed.path == "/sess-1":
                put_urls.append(request.url)
            if "/manifests/" in parsed.path:
                manifest_paths_seen.append(parsed.path)
            resp = super().__call__(request)
            if (
                request.method == "POST"
                and "/blobs/uploads/" in parsed.path
                and resp.status_code == 202
            ):
                return HttpResponse(status_code=202, headers={"Location": "sess-1"})
            return resp

    server = _RelativeAndRedirectOCIServer(two_step_upload=True)
    backend = OCIGHCRBackend("octo/baselines", token="ghp_oci_pat", transport=server)
    lock = _make_sealed_lock()

    assert not backend.exists("v1:alpha")
    snap = backend.push(lock, "v1:alpha")
    assert snap.tag == "v1:alpha"
    assert backend.exists("v1:alpha")
    pulled = backend.pull("v1:alpha", tmp_path / "oci_colon_dest")
    assert pulled.lock_sha256 == lock.lock_sha256

    # 1) Relative 202 Location: sess-1 resolved against init_url, not registry root
    assert put_urls
    assert all(
        u.startswith("https://ghcr.io/v2/octo/baselines/blobs/uploads/sess-")
        and "digest=" in u
        for u in put_urls
    )
    # 2) Consistent %3A encoding across exists / push / pull for tags containing ':'
    expected_path = "/v2/octo/baselines/manifests/v1%3Aalpha"
    assert len(manifest_paths_seen) >= 4
    assert set(manifest_paths_seen) == {expected_path}
    # 3) Cross-origin token redirect stripped Basic Authorization header
    assert len(token_headers_seen) == 2
    assert "Authorization" in token_headers_seen[0][1]
    assert all(k.lower() != "authorization" for k in token_headers_seen[1][1])


def test_non_finite_floats_in_lockfile_rejected(tmp_path: Path) -> None:
    store = LocalDirBackend(tmp_path / "store")
    base_lock = _make_sealed_lock()
    raw_dict = base_lock.model_dump(mode="json")
    raw_dict["model"]["params"] = {"temperature": None}
    re_sealed = HarnessLock.model_validate(raw_dict).seal()

    # 1) Tampered YAML with .nan in params (even if valid YAML) -> BaselineIntegrityError on push
    nan_lock_path = tmp_path / "nan.lock.yaml"
    nan_yaml = yaml.safe_dump(re_sealed.model_dump(mode="json"), sort_keys=False)
    nan_yaml = nan_yaml.replace("temperature: null", "temperature: .nan")
    nan_lock_path.write_text(nan_yaml, encoding="utf-8")
    with pytest.raises(BaselineIntegrityError, match="Non-finite float"):
        store.push(nan_lock_path, "v_nan")

    # 2) Tampered YAML with .inf -> BaselineIntegrityError on push
    inf_lock_path = tmp_path / "inf.lock.yaml"
    inf_yaml = yaml.safe_dump(re_sealed.model_dump(mode="json"), sort_keys=False).replace(
        "temperature: null", "temperature: .inf"
    )
    inf_lock_path.write_text(inf_yaml, encoding="utf-8")
    with pytest.raises(BaselineIntegrityError, match="Non-finite float"):
        store.push(inf_lock_path, "v_inf")

    # 3) Stored lock blob with .nan + updated lock_file_sha256 -> BaselineIntegrityError on pull
    store.push(re_sealed, "v_clean")
    manifest_file = next((tmp_path / "store" / "manifests").glob("*.json"))
    manifest_data = json.loads(manifest_file.read_text(encoding="utf-8"))
    nan_bytes = nan_yaml.encode("utf-8")
    nan_digest = sha256_bytes(nan_bytes)
    nan_hex = nan_digest.split(":", 1)[1]
    (tmp_path / "store" / "blobs" / "sha256" / nan_hex).write_bytes(nan_bytes)
    manifest_data["lock_file_sha256"] = nan_digest
    manifest_file.write_text(json.dumps(manifest_data), encoding="utf-8")

    with pytest.raises(BaselineIntegrityError, match="Non-finite float"):
        store.pull("v_clean", tmp_path / "nan_pull_dest")

    # 4) In-memory HarnessLock containing float("nan") -> BaselineIntegrityError on push
    nan_model_lock = HarnessLock(
        model=ModelSpec(
            provider="ollama",
            model_id="qwen2.5-coder:32b",
            params={"t": float("nan")},
        ),
        harness=re_sealed.harness,
        tools=re_sealed.tools,
        environment=re_sealed.environment,
        scorer=re_sealed.scorer,
    ).seal()
    with pytest.raises(BaselineIntegrityError, match="Non-finite float"):
        store.push(nan_model_lock, "v_mem_nan")
