"""Tier 2 boundary, corner, and negative opaque-box E2E tests for Sprint 1 (`F08`-`F11`).

Deferred Import Rule:
    All ``keelci.*`` imports live inside test functions or helper functions so
    ``pytest --collect-only`` and ``ruff check`` succeed cleanly regardless of
    M4/M5 implementation state.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from .conftest import (
    CliResult,
    OfflineGitHubTransport,
    OfflineOCITransport,
    default_tool_definition,
    write_harbor_workspace,
    write_tool_probes_yaml,
)

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _make_sealed_lock(
    *,
    model_id: str = "qwen2.5-coder:32b",
    harness_name: str = "terminus-2",
    harness_version: str = "2.0.0",
    cpus: float = 4.0,
    memory_mb: int = 8192,
    scorer_code: str = "assert True\n",
    tools: list[Any] | None = None,
) -> Any:
    from keelci.manifest.canonical import sha256_canonical
    from keelci.manifest.schema import (
        EnvironmentSpec,
        HarnessLock,
        HarnessSpec,
        ModelSpec,
        ScorerSpec,
    )

    resolved_tools = tools if tools is not None else [_make_tool_spec()]
    return HarnessLock(
        model=ModelSpec(provider="ollama", model_id=model_id),
        harness=HarnessSpec(name=harness_name, version=harness_version),
        tools=resolved_tools,
        environment=EnvironmentSpec(
            docker_image="python:3.12-slim",
            cpus=cpus,
            memory_mb=memory_mb,
            network_mode="allowlist",
            allowed_hosts=["localhost", "127.0.0.1"],
        ),
        scorer=ScorerSpec(
            kind="oracle_test_suite",
            scorer_sha256=sha256_canonical(scorer_code),
        ),
    ).seal()


def _make_tool_spec(
    *,
    name: str = "mcp://repo-search/query_symbols",
    description: str = "Query repository symbols and return timestamps in UTC.",
    read_only: bool | None = True,
    destructive: bool | None = False,
    golden_probe_sha256: str | None = None,
    probes: list[Any] | None = None,
) -> Any:
    from keelci.manifest.schema import (
        MCPAnnotations,
        ToolContractHashes,
        ToolProbeSpec,
        ToolSpec,
    )
    from keelci.manifest.tool_contract import (
        compute_nl_desc_hash,
        compute_wire_schema_hash,
    )

    schema = {"type": "object", "properties": {"symbol": {"type": "string"}}}
    anns = MCPAnnotations(
        readOnlyHint=read_only,
        destructiveHint=destructive,
        idempotentHint=True,
        openWorldHint=False,
    )
    nl_sha, nl_norm = compute_nl_desc_hash(description)
    return ToolSpec(
        name=name,
        transport="mcp-stdio",
        mcp_annotations=anns,
        contract=ToolContractHashes(
            wire_schema_sha256=compute_wire_schema_hash(schema, annotations=anns),
            nl_desc_sha256=nl_sha,
            golden_probe_sha256=golden_probe_sha256,
        ),
        nl_description_snapshot=nl_norm,
        probes=(
            probes
            if probes is not None
            else [ToolProbeSpec(id="smoke", mode="read_only_sandbox", args={"symbol": "x"})]
        ),
    )


def _save_lock_file(lock: Any, path: Path) -> Path:
    from keelci.manifest.lockfile import save_lock

    save_lock(lock, path)
    return path


def _write_sample_artifacts(root: Path) -> dict[str, Path]:
    root.mkdir(parents=True, exist_ok=True)
    traj = root / "trajectory.json"
    traj.write_text('{"schema_version": "ATIF-v1.8", "steps": []}\n', encoding="utf-8")
    res_a = root / "res_a.json"
    res_a.write_text('{"reward": 1.0}\n', encoding="utf-8")
    return {"atif/trajectory.json": traj, "a/result.json": res_a}


# ---------------------------------------------------------------------------
# F08: Baseline Store Boundary, Atomicity & Negative Paths
# ---------------------------------------------------------------------------


def test_t2_f08_01_local_dir_atomic_promotion_rolls_back_on_failure_no_temp_leftovers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T2-F08-01: Mid-push/pull os.replace failures leave zero .tmp files & roll back."""
    from keelci.core.baseline_store import BaselineIOError, LocalDirBackend

    store_dir = tmp_path / "store"
    store = LocalDirBackend(store_dir)
    lock = _make_sealed_lock()
    artifacts = _write_sample_artifacts(tmp_path / "src_artifacts")
    store.push(lock, "v1.0", artifacts=artifacts)

    real_replace = os.replace

    def _fail_manifest_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        if "manifests" in str(dst):
            raise OSError("simulated disk full during manifest promote")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _fail_manifest_replace)
    with pytest.raises(BaselineIOError):
        store.push(lock, "v1.1-fail", artifacts=artifacts)
    monkeypatch.setattr(os, "replace", real_replace)

    assert store.exists("v1.1-fail") is False
    assert list(store_dir.rglob("*.tmp")) == []

    dest = tmp_path / "dest"
    dest.mkdir()
    keep_file = dest / "keep.txt"
    keep_file.write_text("original-keep", encoding="utf-8")
    prior_lock = dest / "harness.lock.yaml"
    prior_lock.write_text("original-lock", encoding="utf-8")

    replace_calls = 0

    def _fail_second_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        nonlocal replace_calls
        replace_calls += 1
        if replace_calls == 2:
            raise OSError("simulated I/O failure mid-pull")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _fail_second_replace)
    with pytest.raises(BaselineIOError):
        store.pull("v1.0", dest)
    monkeypatch.setattr(os, "replace", real_replace)

    assert keep_file.read_text(encoding="utf-8") == "original-keep"
    assert prior_lock.read_text(encoding="utf-8") == "original-lock"
    assert not (dest / "atif/trajectory.json").exists()
    assert list(dest.rglob("*.tmp")) == []


def test_t2_f08_02_immutable_tag_collision_rejected_across_all_backends(
    tmp_path: Path,
    offline_github_transport: OfflineGitHubTransport,
    offline_oci_transport: OfflineOCITransport,
) -> None:
    """T2-F08-02: Overwrite=False rejects mismatched baseline tag across all 3 backends."""
    from keelci.core.baseline_store import (
        BaselineIntegrityError,
        GitHubReleaseBackend,
        LocalDirBackend,
        OCIGHCRBackend,
    )

    lock_a = _make_sealed_lock(memory_mb=8192)
    lock_b = _make_sealed_lock(memory_mb=16384)
    backends = [
        LocalDirBackend(tmp_path / "local"),
        GitHubReleaseBackend(
            "octo/repo", token="ghp_offline_token", transport=offline_github_transport
        ),
        OCIGHCRBackend(
            "octo/baselines", token="ghp_oci_offline_pat", transport=offline_oci_transport
        ),
    ]
    for backend in backends:
        backend.push(lock_a, "v1.0-immutable")
        with pytest.raises(BaselineIntegrityError):
            backend.push(lock_b, "v1.0-immutable", overwrite=False)

    # Also verify GitHub 422 already_exists race maps to BaselineIntegrityError.
    offline_github_transport.force_422_already_exists = True
    gh = GitHubReleaseBackend(
        "octo/repo", token="ghp_offline_token", transport=offline_github_transport
    )
    with pytest.raises(BaselineIntegrityError):
        gh.push(lock_b, "v9.9-race", overwrite=False)


def test_t2_f08_03_invalid_tags_artifact_names_and_unsealed_lock_rejected(
    tmp_path: Path,
) -> None:
    """T2-F08-03: Path-traversal artifact names, reserved names, bad tags & unsealed locks fail."""
    from datetime import UTC, datetime

    from keelci.core.baseline_store import (
        BaselineArtifact,
        BaselineIntegrityError,
        BaselineManifest,
        LocalDirBackend,
    )
    from keelci.manifest.schema import HarnessLock

    valid_sha = "sha256:" + "a" * 64
    for bad_name in (
        "",
        "../evil.txt",
        "a/../b.txt",
        "/abs/path.txt",
        "a\\b.txt",
        "bad\x00name.txt",
        "C:drive.txt",
        "harness.lock.yaml",
        "baseline-manifest.json",
    ):
        with pytest.raises(ValidationError):
            BaselineArtifact(name=bad_name, sha256=valid_sha, size_bytes=1)

    for bad_tag in ("", "bad tag", "../evil", "/leading", ".hidden", "a\\b", "sha256:abcd"):
        with pytest.raises(ValidationError):
            BaselineManifest(
                tag=bad_tag,
                lock_sha256=valid_sha,
                lock_file_sha256=valid_sha,
                created_at=datetime.now(UTC),
            )

    sealed = _make_sealed_lock()
    unsealed = HarnessLock(
        model=sealed.model,
        harness=sealed.harness,
        tools=sealed.tools,
        environment=sealed.environment,
        scorer=sealed.scorer,
    )
    store = LocalDirBackend(tmp_path / "store")
    with pytest.raises(BaselineIntegrityError):
        store.push(unsealed, "v1.0-unsealed")

    sample_file = tmp_path / "sample.txt"
    sample_file.write_text("ok", encoding="utf-8")
    with pytest.raises(BaselineIntegrityError):
        store.push(sealed, "v1.0-bad-art", artifacts={"../escape.txt": sample_file})


def test_t2_f08_04_malformed_backend_uris_repo_and_registry_rejected() -> None:
    """T2-F08-04: Malformed GitHub repo, OCI registry/scheme/repo, and 202 missing Location fail."""
    from keelci.core.baseline_store import (
        BaselineIntegrityError,
        BaselineIOError,
        GitHubReleaseBackend,
        OCIGHCRBackend,
    )

    for bad_repo in ("noslash", "/leading", "trailing/", "owner /repo", "owner/re po"):
        with pytest.raises(BaselineIntegrityError):
            GitHubReleaseBackend(bad_repo)

    with pytest.raises(BaselineIntegrityError):
        OCIGHCRBackend("octo/repo", scheme="ftp")
    with pytest.raises(BaselineIntegrityError):
        OCIGHCRBackend("octo/repo", registry="   ")
    for bad_oci_repo in ("", "bad repo", "octo/../evil", "octo/repo?q=1"):
        with pytest.raises(BaselineIntegrityError):
            OCIGHCRBackend(bad_oci_repo)

    bad_oci_transport = OfflineOCITransport(two_step_upload=True)
    bad_oci_transport.omitted_location_on_202 = True
    oci = OCIGHCRBackend("octo/baselines", token="ghp_oci_offline_pat", transport=bad_oci_transport)
    with pytest.raises(BaselineIOError):
        oci.push(_make_sealed_lock(), "v1.0-no-location")


def test_t2_f08_05_missing_baseline_and_missing_artifact_source_raise_io_error(
    tmp_path: Path,
    offline_github_transport: OfflineGitHubTransport,
    offline_oci_transport: OfflineOCITransport,
) -> None:
    """T2-F08-05: Missing baseline tag/digest and missing source artifact raise BaselineIOError."""
    from keelci.core.baseline_store import (
        BaselineIOError,
        GitHubReleaseBackend,
        LocalDirBackend,
        OCIGHCRBackend,
    )

    local = LocalDirBackend(tmp_path / "local")
    gh = GitHubReleaseBackend(
        "octo/repo", token="ghp_offline_token", transport=offline_github_transport
    )
    oci = OCIGHCRBackend(
        "octo/baselines", token="ghp_oci_offline_pat", transport=offline_oci_transport
    )

    for idx, backend in enumerate((local, gh, oci)):
        with pytest.raises(BaselineIOError):
            backend.pull("nonexistent-tag", tmp_path / f"missing_{idx}")

    with pytest.raises(BaselineIOError):
        gh.pull("sha256:" + "a" * 64, tmp_path / "gh_digest")

    with pytest.raises(BaselineIOError):
        local.push(
            _make_sealed_lock(),
            "v1.0-missing-src",
            artifacts={"missing.json": tmp_path / "does_not_exist.json"},
        )


def test_t2_f08_06_empty_and_zero_byte_artifact_and_empty_metadata_roundtrip(
    tmp_path: Path,
) -> None:
    """T2-F08-06: Zero-artifact bundle and 0-byte artifact file round-trip cleanly."""
    from keelci.core.baseline_store import LocalDirBackend

    store = LocalDirBackend(tmp_path / "store")
    lock = _make_sealed_lock()

    snap_no_art = store.push(lock, "v1.0-no-art", artifacts=None, metadata={})
    assert snap_no_art.manifest.artifacts == []
    assert snap_no_art.manifest.metadata == {}
    pulled_no_art = store.pull("v1.0-no-art", tmp_path / "dest_no_art")
    assert pulled_no_art.artifacts == {}
    assert pulled_no_art.lock.verify_integrity() is True

    zero_file = tmp_path / "empty.log"
    zero_file.write_bytes(b"")
    snap_zero = store.push(lock, "v1.0-zero-art", artifacts={"logs/empty.log": zero_file})
    assert snap_zero.manifest.artifacts[0].size_bytes == 0
    pulled_zero = store.pull("v1.0-zero-art", tmp_path / "dest_zero_art")
    assert (tmp_path / "dest_zero_art" / "logs/empty.log").read_bytes() == b""
    assert pulled_zero.artifacts["logs/empty.log"].stat().st_size == 0


# ---------------------------------------------------------------------------
# F09: Baseline Integrity & I/O Error Boundaries
# ---------------------------------------------------------------------------


def test_t2_f09_01_tampered_lock_blob_on_disk_raises_baseline_integrity_error(
    tmp_path: Path,
    offline_github_transport: OfflineGitHubTransport,
) -> None:
    """T2-F09-01: Tampering stored lockfile on disk or remote raises BaselineIntegrityError."""
    from keelci.core.baseline_store import (
        BaselineIntegrityError,
        GitHubReleaseBackend,
        LocalDirBackend,
    )

    store_dir = tmp_path / "local_store"
    local = LocalDirBackend(store_dir)
    lock = _make_sealed_lock()
    local.push(lock, "v1.0-tamper")

    manifest_file = next((store_dir / "manifests").glob("*.json"))
    manifest_data = json.loads(manifest_file.read_text(encoding="utf-8"))
    lock_hex = manifest_data["lock_file_sha256"].split(":", 1)[1]
    lock_blob = store_dir / "blobs" / "sha256" / lock_hex
    tampered_dict = yaml.safe_load(lock_blob.read_text(encoding="utf-8"))
    tampered_dict["environment"]["memory_mb"] = 999999
    lock_blob.write_text(yaml.safe_dump(tampered_dict), encoding="utf-8")

    clean_dest = tmp_path / "clean_dest"
    with pytest.raises(BaselineIntegrityError):
        local.pull("v1.0-tamper", clean_dest)
    assert not (clean_dest / "harness.lock.yaml").exists()

    # Dual-tamper: write un-resealed tampered bytes at the matching CAS blob path and update
    # manifest lock_file_sha256 so pull(..., expected_lock_sha256=None) reaches and fails
    # HarnessLock.verify_integrity().
    tampered_bytes = lock_blob.read_bytes()
    tampered_hex = hashlib.sha256(tampered_bytes).hexdigest()
    (store_dir / "blobs" / "sha256" / tampered_hex).write_bytes(tampered_bytes)
    manifest_data["lock_file_sha256"] = f"sha256:{tampered_hex}"
    manifest_file.write_text(json.dumps(manifest_data), encoding="utf-8")
    clean_dest_dual = tmp_path / "clean_dest_dual"
    with pytest.raises(BaselineIntegrityError):
        local.pull("v1.0-tamper", clean_dest_dual, expected_lock_sha256=None)
    assert not (clean_dest_dual / "harness.lock.yaml").exists()

    gh = GitHubReleaseBackend(
        "octo/repo", token="ghp_offline_token", transport=offline_github_transport
    )
    gh.push(lock, "v1.0-gh-tamper")
    offline_github_transport.corrupt_asset_name = "harness.lock.yaml"
    gh_dest = tmp_path / "gh_dest"
    with pytest.raises(BaselineIntegrityError):
        gh.pull("v1.0-gh-tamper", gh_dest)
    assert not (gh_dest / "harness.lock.yaml").exists()


def test_t2_f09_02_tampered_artifact_size_or_digest_raises_baseline_integrity_error(
    tmp_path: Path,
    offline_oci_transport: OfflineOCITransport,
) -> None:
    """T2-F09-02: Altered artifact blob or omitted OCI layer raises BaselineIntegrityError."""
    from keelci.core.baseline_store import (
        BaselineIntegrityError,
        LocalDirBackend,
        OCIGHCRBackend,
    )

    artifacts = _write_sample_artifacts(tmp_path / "art")
    lock = _make_sealed_lock()

    store_dir = tmp_path / "local_store"
    local = LocalDirBackend(store_dir)
    snap_local = local.push(lock, "v1.0-art", artifacts=artifacts)
    art_hex = snap_local.manifest.artifacts[0].sha256.split(":", 1)[1]
    (store_dir / "blobs" / "sha256" / art_hex).write_bytes(b"corrupted")
    with pytest.raises(BaselineIntegrityError):
        local.pull("v1.0-art", tmp_path / "dest_local")

    oci = OCIGHCRBackend(
        "octo/baselines", token="ghp_oci_offline_pat", transport=offline_oci_transport
    )
    snap_oci = oci.push(lock, "v1.0-oci-art", artifacts=artifacts)
    offline_oci_transport.corrupt_blob_digest = snap_oci.manifest.artifacts[0].sha256
    with pytest.raises(BaselineIntegrityError):
        oci.pull("v1.0-oci-art", tmp_path / "dest_oci_blob")

    offline_oci_transport.corrupt_blob_digest = None
    offline_oci_transport.drop_manifest_layer_title = "a/result.json"
    with pytest.raises(BaselineIntegrityError):
        oci.pull("v1.0-oci-art", tmp_path / "dest_oci_layer")


def test_t2_f09_03_wrong_expected_lock_sha256_and_invalid_digest_format(
    tmp_path: Path,
) -> None:
    """T2-F09-03: Wrong or malformed expected_lock_sha256 raises BaselineIntegrityError."""
    from keelci.core.baseline_store import BaselineIntegrityError, LocalDirBackend

    store = LocalDirBackend(tmp_path / "store")
    lock = _make_sealed_lock()
    store.push(lock, "v1.0-sha")

    for bad_expected in ("sha256:" + "0" * 64, "not-a-sha256", "sha256:xyz"):
        dest = tmp_path / f"dest_{abs(hash(bad_expected))}"
        with pytest.raises(BaselineIntegrityError):
            store.pull("v1.0-sha", dest, expected_lock_sha256=bad_expected)
        assert not (dest / "harness.lock.yaml").exists()


def test_t2_f09_04_http_404_503_and_auth_401_403_raise_baseline_io_error(
    tmp_path: Path,
    offline_github_transport: OfflineGitHubTransport,
    offline_oci_transport: OfflineOCITransport,
) -> None:
    """T2-F09-04: HTTP 401/403/404/500/503 map to BaselineIOError with zero token leakage."""
    from keelci.core.baseline_store import (
        BaselineIOError,
        GitHubReleaseBackend,
        OCIGHCRBackend,
    )

    secret_gh = "ghp_super_secret_gh_tok"
    offline_github_transport.expected_token = secret_gh
    gh = GitHubReleaseBackend("octo/repo", token=secret_gh, transport=offline_github_transport)
    gh.push(_make_sealed_lock(), "v1.0")

    for status in (401, 403, 404, 500, 503):
        offline_github_transport.forced_status = status
        with pytest.raises(BaselineIOError) as exc_info:
            gh.pull("v1.0", tmp_path / f"gh_{status}")
        assert secret_gh not in str(exc_info.value)
    offline_github_transport.forced_status = None

    secret_oci = "ghp_super_secret_oci_tok"
    oci = OCIGHCRBackend("octo/baselines", token=secret_oci, transport=offline_oci_transport)
    oci.push(_make_sealed_lock(), "v1.0")
    offline_oci_transport.reject_after_token = True
    with pytest.raises(BaselineIOError) as oci_exc:
        oci.pull("v1.0", tmp_path / "oci_403")
    assert secret_oci not in str(oci_exc.value)
    assert offline_oci_transport.issued_token not in str(oci_exc.value)


def test_t2_f09_05_urllib_timeout_urlerror_and_redirect_loop_raise_baseline_io_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T2-F09-05: TimeoutError, URLError, HTTPException, and >5 redirects raise BaselineIOError."""
    from keelci.core.baseline_store import (
        BaselineIOError,
        HttpRequest,
        UrllibHttpTransport,
    )

    transport = UrllibHttpTransport()

    for exc in (
        urllib.error.URLError("dns lookup failed"),
        TimeoutError("socket timed out"),
        http.client.HTTPException("bad http chunk"),
        OSError("connection reset by peer"),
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

    class _LoopResp:
        def __init__(self) -> None:
            self.status = 302
            self.headers = {"Location": "https://ghcr.io/v2/loop"}

        def read(self) -> bytes:
            return b""

        def getcode(self) -> int:
            return 302

        def __enter__(self) -> _LoopResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=30.0: _LoopResp())
    with pytest.raises(BaselineIOError):
        transport.send(HttpRequest(method="GET", url="https://ghcr.io/v2/loop"))


def test_t2_f09_06_corrupt_yaml_or_json_manifest_on_pull_raises_baseline_integrity_error(
    tmp_path: Path,
    offline_github_transport: OfflineGitHubTransport,
    offline_oci_transport: OfflineOCITransport,
) -> None:
    """T2-F09-06: Corrupt UTF-8, NaN JSON manifest, or mismatched Docker-Content-Digest fail."""
    from keelci.core.baseline_store import (
        BaselineIntegrityError,
        GitHubReleaseBackend,
        LocalDirBackend,
        OCIGHCRBackend,
    )

    store_dir = tmp_path / "local_store"
    local = LocalDirBackend(store_dir)
    local.push(_make_sealed_lock(), "v1.0-bad-json")
    manifest_file = next((store_dir / "manifests").glob("*.json"))
    manifest_file.write_text('{"tag": "v1.0-bad-json", "bad": NaN}', encoding="utf-8")
    with pytest.raises(BaselineIntegrityError):
        local.pull("v1.0-bad-json", tmp_path / "dest_nan")

    gh = GitHubReleaseBackend(
        "octo/repo", token="ghp_offline_token", transport=offline_github_transport
    )
    gh.push(_make_sealed_lock(), "v1.0-bad-utf8")
    offline_github_transport.corrupt_manifest_bytes = b"\xff\xfe\x00\x80"
    with pytest.raises(BaselineIntegrityError):
        gh.pull("v1.0-bad-utf8", tmp_path / "dest_utf8")

    oci = OCIGHCRBackend(
        "octo/baselines", token="ghp_oci_offline_pat", transport=offline_oci_transport
    )
    oci.push(_make_sealed_lock(), "v1.0-bad-hdr")
    offline_oci_transport.tamper_manifest_digest_header = "sha256:" + "f" * 64
    with pytest.raises(BaselineIntegrityError):
        oci.pull("v1.0-bad-hdr", tmp_path / "dest_hdr")


# ---------------------------------------------------------------------------
# F10: 5-Layer CLI Diff Cards Boundary & Negative Cases
# ---------------------------------------------------------------------------


def test_t2_f10_01_diff_narrow_columns_wraps_long_tool_and_model_names_without_crash(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T2-F10-01: [S1-04] 120-char model and tool names render cleanly under COLUMNS=80."""
    long_model = "qwen2.5-coder-" + ("x" * 110)
    long_tool = "mcp://very-long-server-name/" + ("query_symbol_" * 8) + "end"
    base_lock = _make_sealed_lock(
        model_id="qwen2.5-coder:32b",
        tools=[_make_tool_spec(name=long_tool, description="Query symbols in UTC.")],
    )
    cand_lock = _make_sealed_lock(
        model_id=long_model,
        tools=[_make_tool_spec(name=long_tool, description="Query symbols in UTC.")],
    )
    base_p = _save_lock_file(base_lock, tmp_path / "base.lock.yaml")
    cand_p = _save_lock_file(cand_lock, tmp_path / "cand.lock.yaml")

    res = cli_subprocess(
        "diff",
        str(base_p),
        str(cand_p),
        env={"NO_COLOR": "1", "TERM": "dumb", "COLUMNS": "80"},
    )
    assert res.returncode == 0, res.stderr
    assert ANSI_RE.search(res.stdout) is None
    lowered = res.stdout.lower()
    for layer in ("model", "harness", "tools", "environment", "scorer"):
        assert layer in lowered
    assert "changed" in lowered


def test_t2_f10_02_diff_zero_tool_lockfiles_renders_5_layer_card_with_tools_ok(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T2-F10-02: [S1-04] Zero-tool lockfiles (tools=[]) render Tools=OK without crash."""
    base_lock = _make_sealed_lock(tools=[])
    cand_lock = _make_sealed_lock(tools=[])
    base_p = _save_lock_file(base_lock, tmp_path / "base.lock.yaml")
    cand_p = _save_lock_file(cand_lock, tmp_path / "cand.lock.yaml")

    res = cli_subprocess("diff", str(base_p), str(cand_p))
    assert res.returncode == 0, res.stderr
    lowered = res.stdout.lower()
    for layer in ("model", "harness", "tools", "environment", "scorer"):
        assert layer in lowered
    assert "ok" in lowered

    res_json = cli_subprocess("diff", str(base_p), str(cand_p), "--json")
    assert res_json.returncode == 0
    assert json.loads(res_json.stdout)["tool_contract_diffs"] == []


def test_t2_f10_03_diff_no_verify_flag_allows_tampered_lockfile_and_clean_card(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T2-F10-03: [S1-04] Default diff rejects tampered lockfile (Exit 2); --no-verify proceeds."""
    base = _save_lock_file(_make_sealed_lock(), tmp_path / "base.lock.yaml")
    tampered = _save_lock_file(_make_sealed_lock(), tmp_path / "tampered.lock.yaml")
    data = yaml.safe_load(tampered.read_text(encoding="utf-8"))
    data["environment"]["cpus"] = 16.0
    tampered.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    res_strict = cli_subprocess("diff", str(base), str(tampered))
    assert res_strict.returncode == 2
    assert res_strict.stdout == ""
    assert "Traceback" not in res_strict.stderr

    res_noverify = cli_subprocess("diff", str(base), str(tampered), "--no-verify")
    assert res_noverify.returncode == 0, res_noverify.stderr
    lowered = res_noverify.stdout.lower()
    for layer in ("model", "harness", "tools", "environment", "scorer"):
        assert layer in lowered
    assert "changed" in lowered


def test_t2_f10_04_diff_json_bypasses_rich_cards_and_ansi_even_with_force_color(
    tmp_path: Path,
    cli_color_runner: Callable[..., CliResult],
) -> None:
    """T2-F10-04: --json completely suppresses Rich box cards and ANSI even with FORCE_COLOR=1."""
    base = _save_lock_file(_make_sealed_lock(), tmp_path / "base.lock.yaml")
    cand = _save_lock_file(
        _make_sealed_lock(
            tools=[
                _make_tool_spec(
                    description="Query repository symbols and return timestamps in local."
                )
            ]
        ),
        tmp_path / "cand.lock.yaml",
    )

    res = cli_color_runner("diff", str(base), str(cand), "--json")
    assert res.returncode == 3
    assert res.stderr == ""
    assert ANSI_RE.search(res.stdout) is None
    for box_char in ("┌", "│", "─", "╭", "╰"):
        assert box_char not in res.stdout
    parsed = json.loads(res.stdout)
    assert parsed["recommended_exit_code"] == 3


def test_t2_f10_05_diff_environment_only_vs_tool_only_preserves_tool_env_json_axis(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T2-F10-05: [S1-04] Environment-only vs Tool-only keep 'TOOL_ENV' in JSON & split UI."""
    base = _save_lock_file(_make_sealed_lock(), tmp_path / "base.lock.yaml")
    env_only = _save_lock_file(_make_sealed_lock(cpus=12.0), tmp_path / "env_only.lock.yaml")
    tool_only = _save_lock_file(
        _make_sealed_lock(
            tools=[
                _make_tool_spec(),
                _make_tool_spec(name="mcp://repo-search/extra_tool", description="Extra helper."),
            ]
        ),
        tmp_path / "tool_only.lock.yaml",
    )

    env_json = cli_subprocess("diff", str(base), str(env_only), "--json")
    assert env_json.returncode == 0
    env_payload = json.loads(env_json.stdout)
    assert "TOOL_ENV" in env_payload["changed_axes"]
    assert env_payload["environment_changed"] is True
    assert env_payload["tool_contract_diffs"] == []

    tool_json = cli_subprocess("diff", str(base), str(tool_only), "--json")
    assert tool_json.returncode == 0
    tool_payload = json.loads(tool_json.stdout)
    assert "TOOL_ENV" in tool_payload["changed_axes"]
    assert tool_payload["environment_changed"] is False
    assert len(tool_payload["tool_contract_diffs"]) == 1

    tool_ui = cli_subprocess("diff", str(base), str(tool_only))
    assert tool_ui.returncode == 0
    out_upper = tool_ui.stdout.upper()
    assert "TOOLS" in out_upper
    assert "WARN" in out_upper


def test_t2_f10_06_diff_combined_scorer_drift_and_blocking_tool_drift_priorities(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T2-F10-06: [S1-04] Removed tool + SCORER_DRIFT sets Tools=BLOCKED & Scorer=SCORER_DRIFT."""
    base = _save_lock_file(_make_sealed_lock(), tmp_path / "base.lock.yaml")
    cand = _save_lock_file(
        _make_sealed_lock(tools=[], scorer_code="assert False\n"),
        tmp_path / "cand.lock.yaml",
    )

    res = cli_subprocess("diff", str(base), str(cand))
    assert res.returncode == 3
    upper = res.stdout.upper()
    assert "TOOLS" in upper
    assert "BLOCKED" in upper
    assert "SCORER" in upper
    assert "SCORER_DRIFT" in upper


# ---------------------------------------------------------------------------
# F11: Golden Probe Table & Rich Diagnostics Boundary / Negative Cases
# ---------------------------------------------------------------------------


def test_t2_f11_01_diff_json_error_routing_strictly_to_stderr_with_empty_stdout(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T2-F11-01: --json errors exit 2/5 with stdout=='' and diagnostics on stderr."""
    missing = tmp_path / "nonexistent.lock.yaml"
    res_diff = cli_subprocess("diff", str(missing), str(missing), "--json")
    assert res_diff.returncode == 2
    assert res_diff.stdout == ""
    assert res_diff.stderr.strip() != ""
    assert "Traceback" not in res_diff.stderr

    store_dir = tmp_path / "empty_store"
    res_pull = cli_subprocess(
        "baseline",
        "pull",
        "no-such-tag",
        str(tmp_path / "dest"),
        "--store-dir",
        str(store_dir),
        "--json",
    )
    assert res_pull.returncode == 5
    assert res_pull.stdout == ""
    assert res_pull.stderr.strip() != ""
    assert "Traceback" not in res_pull.stderr

    valid_lock = _save_lock_file(_make_sealed_lock(), tmp_path / "valid.lock.yaml")
    res_push_missing = cli_subprocess(
        "baseline",
        "push",
        str(valid_lock),
        "--tag",
        "v1.0-missing-art",
        "--store-dir",
        str(store_dir),
        "--artifact",
        f"missing={tmp_path / 'missing.json'}",
        "--json",
    )
    assert res_push_missing.returncode == 5
    assert res_push_missing.stdout == ""
    assert res_push_missing.stderr.strip() != ""
    assert "Traceback" not in res_push_missing.stderr


def test_t2_f11_02_unsafe_probe_error_panel_mentions_readonlyhint_or_fixture_server(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T2-F11-02: [S1-04] UnsafeProbeError Rich panel explains readOnlyHint or fixture_server."""
    ws = write_harbor_workspace(
        tmp_path / "ws",
        tools=[
            default_tool_definition(
                name="mcp://repo-ops/write_file",
                annotations={"readOnlyHint": True, "destructiveHint": True},
                probes=[],
            )
        ],
    )
    probes_path = write_tool_probes_yaml(
        tmp_path,
        probes={
            "mcp://repo-ops/write_file": [
                {"id": "unsafe_live", "mode": "read_only_sandbox", "args": {"path": "x"}}
            ]
        },
    )
    res = cli_subprocess(
        "lock",
        "--tools-json",
        str(ws["tools_json"]),
        "--tool-probes",
        str(probes_path),
        "-o",
        str(tmp_path / "out.lock.yaml"),
    )
    assert res.returncode == 2
    assert res.stdout == ""
    assert "Traceback" not in res.stderr
    lowered = res.stderr.lower()
    assert "readonlyhint" in lowered or "fixture_server" in lowered


def test_t2_f11_03_diff_unsafe_unannotated_probe_in_lockfile_shows_blocked_in_probe_table(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T2-F11-03: [S1-04] Golden Probe table distinguishes safe probes vs blocked mutating tools."""
    from keelci.manifest.probe_runner import FixtureProbeRunner, seal_lock_with_probes_sync
    from keelci.manifest.schema import ToolProbeSpec

    safe_tool = _make_tool_spec(
        name="mcp://repo-search/read_file",
        read_only=True,
        destructive=False,
        probes=[ToolProbeSpec(id="ro_smoke", mode="read_only_sandbox")],
    )
    sealed_safe_lock, _ = seal_lock_with_probes_sync(
        _make_sealed_lock(tools=[safe_tool]),
        FixtureProbeRunner({"mcp://repo-search/read_file": {"structuredContent": {"ok": True}}}),
    )

    unsafe_mutating_tool = _make_tool_spec(
        name="mcp://repo-ops/drop_table",
        description="Drop database table immediately.",
        read_only=False,
        destructive=True,
        probes=[ToolProbeSpec(id="unsafe_probe", mode="read_only_sandbox")],
    )
    combined_lock = _make_sealed_lock(tools=[sealed_safe_lock.tools[0], unsafe_mutating_tool])
    lock_p = _save_lock_file(combined_lock, tmp_path / "combined.lock.yaml")

    res = cli_subprocess("diff", str(lock_p), str(lock_p))
    assert res.returncode == 0, res.stderr
    lowered = res.stdout.lower()
    assert "probe" in lowered
    assert "mcp://repo-search/read_file" in res.stdout
    assert "mcp://repo-ops/drop_table" in res.stdout
    assert "unsafe" in lowered or "blocked" in lowered


def test_t2_f11_04_diff_mixed_probe_statuses_strict_vs_no_strict_probes(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T2-F11-04: [S1-04] Mixed probes (sealed + unprobed + removed) respect --strict-probes."""
    from keelci.manifest.probe_runner import FixtureProbeRunner, seal_lock_with_probes_sync
    from keelci.manifest.schema import ToolProbeSpec

    t_sealed_raw = _make_tool_spec(
        name="mcp://repo/sealed",
        probes=[ToolProbeSpec(id="p1", mode="read_only_sandbox")],
    )
    t_removed_raw = _make_tool_spec(
        name="mcp://repo/removed_probe",
        probes=[ToolProbeSpec(id="p2", mode="fixture_server")],
    )
    t_unprobed = _make_tool_spec(name="mcp://repo/unprobed", probes=[])

    base_sealed, _ = seal_lock_with_probes_sync(
        _make_sealed_lock(tools=[t_sealed_raw, t_removed_raw, t_unprobed]),
        FixtureProbeRunner(
            {
                "mcp://repo/sealed": {"structuredContent": {"ok": True}},
                "mcp://repo/removed_probe": {"structuredContent": {"ok": True}},
            }
        ),
    )
    cand_sealed, _ = seal_lock_with_probes_sync(
        _make_sealed_lock(
            tools=[
                t_sealed_raw,
                _make_tool_spec(name="mcp://repo/removed_probe", probes=[]),
                t_unprobed,
            ]
        ),
        FixtureProbeRunner({"mcp://repo/sealed": {"structuredContent": {"ok": True}}}),
    )

    base_p = _save_lock_file(base_sealed, tmp_path / "base.lock.yaml")
    cand_p = _save_lock_file(cand_sealed, tmp_path / "cand.lock.yaml")

    res_strict = cli_subprocess("diff", str(base_p), str(cand_p))
    assert res_strict.returncode == 3
    assert "probe" in res_strict.stdout.lower()
    assert "critical_probe_removed" in res_strict.stdout.lower()

    res_lenient = cli_subprocess("diff", str(base_p), str(cand_p), "--no-strict-probes")
    assert res_lenient.returncode == 0
    assert "warn_probe_removed" in res_lenient.stdout.lower()


def test_t2_f11_05_cli_invalid_flags_missing_args_and_directory_path_exit_2(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T2-F11-05: Unknown flags, missing args, directory path, and bad --artifact exit 2."""
    res_flag = cli_subprocess("diff", "--bogus-flag")
    assert res_flag.returncode == 2
    assert "Traceback" not in res_flag.stderr

    one_lock = _save_lock_file(_make_sealed_lock(), tmp_path / "one.lock.yaml")
    res_missing_arg = cli_subprocess("diff", str(one_lock))
    assert res_missing_arg.returncode == 2
    assert "Traceback" not in res_missing_arg.stderr

    dir_path = tmp_path / "a_directory"
    dir_path.mkdir()
    res_dir = cli_subprocess("diff", str(dir_path), str(one_lock))
    assert res_dir.returncode == 2
    assert res_dir.stdout == ""
    assert "Traceback" not in res_dir.stderr

    res_bad_art = cli_subprocess(
        "baseline",
        "push",
        str(one_lock),
        "--tag",
        "v1.0",
        "--artifact",
        "missing_equals",
        "--json",
    )
    assert res_bad_art.returncode == 2
    assert res_bad_art.stdout == ""
    assert "Traceback" not in res_bad_art.stderr


def test_t2_f11_06_no_color_compatibility_on_probe_table_and_diagnostic_panels(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T2-F11-06: [S1-04] NO_COLOR=1 emits zero ANSI escapes on Probe table & Exit 3 panel."""
    base = _save_lock_file(_make_sealed_lock(scorer_code="assert 1 == 1\n"), tmp_path / "b.yaml")
    cand = _save_lock_file(_make_sealed_lock(scorer_code="assert 1 == 2\n"), tmp_path / "c.yaml")

    res = cli_subprocess(
        "diff",
        str(base),
        str(cand),
        env={"NO_COLOR": "1", "TERM": "dumb", "COLUMNS": "200"},
    )
    assert res.returncode == 3
    assert ANSI_RE.search(res.stdout) is None
    assert ANSI_RE.search(res.stderr) is None
    assert "golden probe status" in res.stdout.lower()
    assert "probe" in res.stdout.lower()
    combined = (res.stdout + "\n" + res.stderr).lower()
    assert "$0" in combined or "regrade" in combined
