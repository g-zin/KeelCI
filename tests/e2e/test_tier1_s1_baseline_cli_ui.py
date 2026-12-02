"""Tier 1 happy-path opaque-box E2E tests for Sprint 1 (`F08`-`F11`).

Deferred Import Rule:
    All ``keelci.*`` imports live inside test functions or helper functions so
    ``pytest --collect-only`` and ``ruff check`` succeed cleanly regardless of
    M4/M5 implementation state.
"""

from __future__ import annotations

import json
import re
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from .conftest import (
    CliResult,
    OfflineGitHubTransport,
    OfflineOCITransport,
    default_tool_definition,
    write_harbor_workspace,
    write_tool_probes_yaml,
)

SHA256_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _make_sealed_lock(
    *,
    model_id: str = "qwen2.5-coder:32b",
    harness_version: str = "2.0.0",
    cpus: float = 4.0,
    memory_mb: int = 8192,
    tool_desc: str = "Query repository symbols and return timestamps in UTC.",
    scorer_code: str = "assert True\n",
    golden_probe_sha256: str | None = None,
    probes: list[Any] | None = None,
    read_only: bool | None = True,
    destructive: bool | None = False,
) -> Any:
    from keelci.manifest.canonical import sha256_canonical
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
    nl_sha, nl_norm = compute_nl_desc_hash(tool_desc)
    tool_probes = (
        probes
        if probes is not None
        else [ToolProbeSpec(id="smoke", mode="read_only_sandbox", args={"symbol": "HarnessLock"})]
    )
    return HarnessLock(
        model=ModelSpec(provider="ollama", model_id=model_id),
        harness=HarnessSpec(name="terminus-2", version=harness_version),
        tools=[
            ToolSpec(
                name="mcp://repo-search/query_symbols",
                transport="mcp-stdio",
                mcp_annotations=anns,
                contract=ToolContractHashes(
                    wire_schema_sha256=compute_wire_schema_hash(schema, annotations=anns),
                    nl_desc_sha256=nl_sha,
                    golden_probe_sha256=golden_probe_sha256,
                ),
                nl_description_snapshot=nl_norm,
                probes=tool_probes,
            )
        ],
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


def _save_lock_file(lock: Any, path: Path) -> Path:
    from keelci.manifest.lockfile import save_lock

    save_lock(lock, path)
    return path


# ---------------------------------------------------------------------------
# F08: Immutable Baseline Store Backends (`keelci.core.baseline_store`)
# ---------------------------------------------------------------------------


def test_t1_f08_01_local_dir_backend_push_pull_roundtrip_with_artifacts(tmp_path: Path) -> None:
    """T1-F08-01: LocalDirBackend implements BaselineStoreProtocol & round-trips artifacts."""
    from keelci.core.baseline_store import (
        BaselineSnapshot,
        BaselineStoreBackend,
        BaselineStoreProtocol,
        LocalDirBackend,
    )
    from keelci.manifest.lockfile import load_lock

    store = LocalDirBackend(tmp_path / "store")
    assert isinstance(store, BaselineStoreProtocol)
    assert isinstance(store, BaselineStoreBackend)

    lock = _make_sealed_lock()
    lock_file = _save_lock_file(lock, tmp_path / "src" / "harness.lock.yaml")
    artifacts = _write_sample_artifacts(tmp_path / "src_artifacts")

    assert store.exists("releases/v1.0-gold") is False
    pushed = store.push(
        lock_file,
        "releases/v1.0-gold",
        artifacts=artifacts,
        anchor_tag="v1.0-gold",
        metadata={"suite": "harbor-core", "n_tasks": 12},
    )
    assert isinstance(pushed, BaselineSnapshot)
    assert pushed.backend == "local_dir"
    assert pushed.tag == "releases/v1.0-gold"
    assert pushed.lock_sha256 == lock.lock_sha256
    assert SHA256_RE.fullmatch(pushed.manifest_sha256)
    assert store.exists("releases/v1.0-gold") is True
    assert store.exists(lock.lock_sha256) is True

    dest = tmp_path / "pulled"
    pulled = store.pull("releases/v1.0-gold", dest, expected_lock_sha256=lock.lock_sha256)
    assert pulled.lock.verify_integrity() is True
    assert pulled.lock_path == dest / "harness.lock.yaml"
    assert load_lock(dest / "harness.lock.yaml", verify=True).lock_sha256 == lock.lock_sha256
    assert pulled.manifest.anchor_tag == "v1.0-gold"
    assert pulled.manifest.metadata == {"suite": "harbor-core", "n_tasks": 12}
    for rel_name, src_path in artifacts.items():
        assert (dest / rel_name).read_bytes() == src_path.read_bytes()


def test_t1_f08_02_local_dir_backend_pull_by_digest_and_idempotent_push(tmp_path: Path) -> None:
    """T1-F08-02: LocalDirBackend supports idempotent re-push and pull by sha256:<hex>."""
    from keelci.core.baseline_store import LocalDirBackend

    store = LocalDirBackend(tmp_path / "store")
    lock = _make_sealed_lock()
    artifacts = _write_sample_artifacts(tmp_path / "src_artifacts")

    first = store.push(lock, "v1.0-gold", artifacts=artifacts, anchor_tag="v1.0-gold")
    second = store.push(lock, "v1.0-gold", artifacts=artifacts, anchor_tag="v1.0-gold")
    assert second.lock_sha256 == first.lock_sha256
    assert second.manifest_sha256 == first.manifest_sha256

    dest = tmp_path / "pulled_by_digest"
    pulled = store.pull(lock.lock_sha256, dest)
    assert pulled.tag == "v1.0-gold"
    assert pulled.lock_sha256 == lock.lock_sha256
    assert pulled.lock.verify_integrity() is True
    assert (dest / "a/result.json").read_bytes() == artifacts["a/result.json"].read_bytes()


def test_t1_f08_03_github_release_backend_offline_push_pull(
    tmp_path: Path,
    offline_github_transport: OfflineGitHubTransport,
) -> None:
    """T1-F08-03: GitHubReleaseBackend pushes manifest last and pulls colliding paths offline."""
    from keelci.core.baseline_store import BaselineStoreProtocol, GitHubReleaseBackend

    backend = GitHubReleaseBackend(
        "octo/repo",
        token="ghp_offline_token",
        transport=offline_github_transport,
    )
    assert isinstance(backend, BaselineStoreProtocol)
    lock = _make_sealed_lock()
    artifacts = _write_sample_artifacts(tmp_path / "src_artifacts")

    assert backend.exists("v1.0-gold") is False
    snap = backend.push(lock, "v1.0-gold", artifacts=artifacts, anchor_tag="v1.0-gold")
    assert snap.backend == "github_release"
    assert backend.exists("v1.0-gold") is True
    assert offline_github_transport.upload_order[0] == "harness.lock.yaml"
    assert offline_github_transport.upload_order[-1] == "baseline-manifest.json"
    assert len(set(offline_github_transport.upload_order)) == 5

    dest = tmp_path / "gh_dest"
    pulled = backend.pull("v1.0-gold", dest, expected_lock_sha256=lock.lock_sha256)
    assert pulled.lock.verify_integrity() is True
    assert (dest / "a/result.json").read_bytes() == artifacts["a/result.json"].read_bytes()
    assert (dest / "b/result.json").read_bytes() == artifacts["b/result.json"].read_bytes()


def test_t1_f08_04_oci_ghcr_backend_offline_push_pull_with_bearer_auth_and_digest(
    tmp_path: Path,
    offline_oci_transport: OfflineOCITransport,
) -> None:
    """T1-F08-04: OCIGHCRBackend exchanges Bearer token, deduplicates blobs, and pulls by digest."""
    from keelci.core.baseline_store import BaselineStoreProtocol, OCIGHCRBackend

    backend = OCIGHCRBackend(
        "ghcr.io/octo/baselines",
        token="ghp_oci_offline_pat",
        transport=offline_oci_transport,
    )
    assert isinstance(backend, BaselineStoreProtocol)
    lock = _make_sealed_lock()
    artifacts = _write_sample_artifacts(tmp_path / "src_artifacts")

    assert backend.exists("v1.0-gold") is False
    snap = backend.push(lock, "v1.0-gold", artifacts=artifacts)
    assert snap.backend == "oci_ghcr"
    assert offline_oci_transport.token_exchanges == 1
    assert backend.exists("v1.0-gold") is True

    # Re-push under mirror tag deduplicates existing lock & artifact blobs via HEAD.
    offline_oci_transport.uploaded_digests.clear()
    snap_mirror = backend.push(lock, "v1.0-mirror", artifacts=artifacts)
    assert len(offline_oci_transport.uploaded_digests) == 1
    assert snap.manifest.lock_file_sha256 not in offline_oci_transport.uploaded_digests

    manifest_digest = snap.location.split("@", 1)[1]
    assert backend.exists(manifest_digest) is True

    dest_tag = tmp_path / "oci_tag"
    pulled_tag = backend.pull("v1.0-gold", dest_tag, expected_lock_sha256=lock.lock_sha256)
    assert pulled_tag.lock.verify_integrity() is True
    assert (dest_tag / "atif/trajectory.json").read_bytes() == (
        artifacts["atif/trajectory.json"].read_bytes()
    )

    dest_dig = tmp_path / "oci_digest"
    pulled_dig = backend.pull(manifest_digest, dest_dig)
    assert pulled_dig.lock_sha256 == snap_mirror.lock_sha256


def test_t1_f08_05_baseline_overwrite_replaces_tag_across_backends(
    tmp_path: Path,
    offline_github_transport: OfflineGitHubTransport,
    offline_oci_transport: OfflineOCITransport,
) -> None:
    """T1-F08-05: overwrite=True replaces existing baseline tags across all 3 backends."""
    from keelci.core.baseline_store import (
        GitHubReleaseBackend,
        LocalDirBackend,
        OCIGHCRBackend,
    )

    lock_v1 = _make_sealed_lock(memory_mb=8192)
    lock_v2 = _make_sealed_lock(memory_mb=16384)
    backends = [
        LocalDirBackend(tmp_path / "local_store"),
        GitHubReleaseBackend(
            "octo/repo", token="ghp_offline_token", transport=offline_github_transport
        ),
        OCIGHCRBackend(
            "octo/baselines", token="ghp_oci_offline_pat", transport=offline_oci_transport
        ),
    ]

    for idx, backend in enumerate(backends):
        snap_1 = backend.push(lock_v1, "v1.0-gold")
        assert snap_1.lock_sha256 == lock_v1.lock_sha256
        snap_2 = backend.push(lock_v2, "v1.0-gold", overwrite=True)
        assert snap_2.lock_sha256 == lock_v2.lock_sha256
        pulled = backend.pull("v1.0-gold", tmp_path / f"dest_{idx}")
        assert pulled.lock_sha256 == lock_v2.lock_sha256


def test_t1_f08_06_cli_baseline_push_pull_local_json_and_diff_workflow(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T1-F08-06: OS subprocess keelci baseline push -> pull -> diff exits 0 cleanly."""
    lock = _make_sealed_lock()
    lock_file = _save_lock_file(lock, tmp_path / "harness.lock.yaml")
    artifacts = _write_sample_artifacts(tmp_path / "art")
    store_dir = tmp_path / "store"
    dest_dir = tmp_path / "pulled"

    push_res = cli_subprocess(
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
    )
    assert push_res.returncode == 0, push_res.stderr
    assert push_res.stderr == ""
    push_json = json.loads(push_res.stdout)
    assert push_json["tag"] == "v1.0-gold"
    assert push_json["lock_sha256"] == lock.lock_sha256

    pull_res = cli_subprocess(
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
    )
    assert pull_res.returncode == 0, pull_res.stderr
    assert pull_res.stderr == ""
    pull_json = json.loads(pull_res.stdout)
    assert pull_json["lock_sha256"] == lock.lock_sha256
    assert (dest_dir / "atif/trajectory.json").read_bytes() == (
        artifacts["atif/trajectory.json"].read_bytes()
    )

    diff_res = cli_subprocess(
        "diff",
        str(lock_file),
        str(dest_dir / "harness.lock.yaml"),
        "--json",
    )
    assert diff_res.returncode == 0, diff_res.stderr
    assert diff_res.stderr == ""
    assert json.loads(diff_res.stdout)["recommended_exit_code"] == 0


# ---------------------------------------------------------------------------
# F09: Baseline Integrity & I/O Errors (`keelci.core.baseline_store`)
# ---------------------------------------------------------------------------


def test_t1_f09_01_pull_verifies_expected_lock_sha256_and_harness_integrity(
    tmp_path: Path,
    offline_github_transport: OfflineGitHubTransport,
    offline_oci_transport: OfflineOCITransport,
) -> None:
    """T1-F09-01: pull() with matching expected_lock_sha256 succeeds and verifies integrity."""
    from keelci.core.baseline_store import (
        GitHubReleaseBackend,
        LocalDirBackend,
        OCIGHCRBackend,
    )

    lock = _make_sealed_lock()
    backends = [
        LocalDirBackend(tmp_path / "local"),
        GitHubReleaseBackend(
            "octo/repo", token="ghp_offline_token", transport=offline_github_transport
        ),
        OCIGHCRBackend(
            "octo/baselines", token="ghp_oci_offline_pat", transport=offline_oci_transport
        ),
    ]
    for idx, backend in enumerate(backends):
        backend.push(lock, "v1.0-verified")
        snap = backend.pull(
            "v1.0-verified",
            tmp_path / f"verified_{idx}",
            expected_lock_sha256=lock.lock_sha256,
        )
        assert snap.lock_sha256 == lock.lock_sha256
        assert snap.lock.verify_integrity() is True


def test_t1_f09_02_manifest_records_lock_file_and_artifact_digests(tmp_path: Path) -> None:
    """T1-F09-02: BaselineManifest captures UTC timestamp, lock_file_sha256, and artifacts."""
    from keelci.core.baseline_store import LocalDirBackend

    store = LocalDirBackend(tmp_path / "store")
    lock = _make_sealed_lock()
    artifacts = _write_sample_artifacts(tmp_path / "art")

    snap = store.push(lock, "v1.0-meta", artifacts=artifacts, anchor_tag="q1-anchor")
    manifest = snap.manifest
    assert manifest.schema_version == "1.0"
    assert manifest.tag == "v1.0-meta"
    assert manifest.anchor_tag == "q1-anchor"
    assert manifest.lock_sha256 == lock.lock_sha256
    assert SHA256_RE.fullmatch(manifest.lock_file_sha256)
    assert manifest.created_at.utcoffset() is not None
    assert [a.name for a in manifest.artifacts] == sorted(artifacts.keys())
    for art in manifest.artifacts:
        assert SHA256_RE.fullmatch(art.sha256)
        assert art.size_bytes == artifacts[art.name].stat().st_size


def test_t1_f09_03_exception_hierarchy_matches_exit_code_contract() -> None:
    """T1-F09-03: BaselineIntegrityError and BaselineIOError match documented hierarchy."""
    from keelci.core.baseline_store import BaselineIntegrityError, BaselineIOError
    from keelci.protocols import ExitCode, KeelCIError

    assert issubclass(BaselineIntegrityError, KeelCIError)
    assert issubclass(BaselineIntegrityError, ValueError)
    assert not issubclass(BaselineIntegrityError, OSError)

    assert issubclass(BaselineIOError, KeelCIError)
    assert issubclass(BaselineIOError, OSError)
    assert not issubclass(BaselineIOError, ValueError)

    assert int(ExitCode.USAGE_CONFIG) == 2
    assert int(ExitCode.INFRA_ERROR) == 5


def test_t1_f09_04_github_redirect_following_strips_auth_cross_origin(
    tmp_path: Path,
    offline_github_transport: OfflineGitHubTransport,
) -> None:
    """T1-F09-04: 302 cross-origin redirect strips Authorization/Cookie before asset fetch."""
    from keelci.core.baseline_store import GitHubReleaseBackend

    offline_github_transport.cross_origin_redirect = True
    backend = GitHubReleaseBackend(
        "octo/repo",
        token="ghp_offline_token",
        transport=offline_github_transport,
    )
    lock = _make_sealed_lock()
    backend.push(lock, "v1.0-redirect")

    dest = tmp_path / "redirect_dest"
    pulled = backend.pull("v1.0-redirect", dest)
    assert pulled.lock_sha256 == lock.lock_sha256
    assert len(offline_github_transport.redirect_headers_seen) >= 2
    for hdrs in offline_github_transport.redirect_headers_seen:
        lowered = {k.lower() for k in hdrs}
        assert "authorization" not in lowered
        assert "cookie" not in lowered


def test_t1_f09_05_urllib_http_transport_offline_success_and_http_error_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T1-F09-05: UrllibHttpTransport returns HttpResponse on 200 and HTTPError 404 offline."""
    import io
    import urllib.error

    from keelci.core.baseline_store import (
        HttpRequest,
        HttpTransportProtocol,
        UrllibHttpTransport,
    )

    transport = UrllibHttpTransport()
    assert isinstance(transport, HttpTransportProtocol)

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

    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout=30.0: _FakeResp(
            200,
            {"Docker-Content-Digest": "sha256:" + "a" * 64},
            b'{"ok": true}',
        ),
    )
    ok_resp = transport.send(HttpRequest(method="GET", url="https://example.invalid/ok"))
    assert ok_resp.status_code == 200
    assert ok_resp.get_header("docker-content-digest") == "sha256:" + "a" * 64
    assert ok_resp.body == b'{"ok": true}'

    def _raise_404(req: urllib.request.Request, timeout: float = 30.0) -> Any:
        raise urllib.error.HTTPError(
            req.full_url,
            404,
            "Not Found",
            {"X-Err": "missing"},  # type: ignore[arg-type]
            io.BytesIO(b"not found"),
        )

    monkeypatch.setattr(urllib.request, "urlopen", _raise_404)
    err_resp = transport.send(HttpRequest(method="GET", url="https://example.invalid/missing"))
    assert err_resp.status_code == 404
    assert err_resp.get_header("x-err") == "missing"
    assert err_resp.body == b"not found"


def test_t1_f09_06_cli_baseline_pull_expected_sha256_mismatch_exits_2_vs_missing_exits_5(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T1-F09-06: CLI baseline pull exits 2 on digest mismatch and 5 on missing tag."""
    lock = _make_sealed_lock()
    lock_file = _save_lock_file(lock, tmp_path / "harness.lock.yaml")
    store_dir = tmp_path / "store"

    push_res = cli_subprocess(
        "baseline",
        "push",
        str(lock_file),
        "--tag",
        "v1.0-gold",
        "--store-dir",
        str(store_dir),
    )
    assert push_res.returncode == 0, push_res.stderr

    bad_sha_dest = tmp_path / "bad_sha_dest"
    mismatch_res = cli_subprocess(
        "baseline",
        "pull",
        "v1.0-gold",
        str(bad_sha_dest),
        "--store-dir",
        str(store_dir),
        "--expected-sha256",
        "sha256:" + "0" * 64,
        "--json",
    )
    assert mismatch_res.returncode == 2
    assert mismatch_res.stdout == ""
    assert "Traceback" not in mismatch_res.stderr
    assert "mismatch" in mismatch_res.stderr.lower()
    assert not (bad_sha_dest / "harness.lock.yaml").exists()

    missing_res = cli_subprocess(
        "baseline",
        "pull",
        "no-such-tag",
        str(tmp_path / "missing_dest"),
        "--store-dir",
        str(store_dir),
        "--json",
    )
    assert missing_res.returncode == 5
    assert missing_res.stdout == ""
    assert "Traceback" not in missing_res.stderr
    assert "not found" in missing_res.stderr.lower()


# ---------------------------------------------------------------------------
# F10: 5-Layer CLI Diff Cards (`keelci.cli.main`, `keelci.cli.ui`)
# ---------------------------------------------------------------------------


def test_t1_f10_01_diff_renders_5_layer_summary_card_all_layers_clean(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T1-F10-01: [S1-04] keelci diff renders all 5 layers (Model/Harness/Tools/Env/Scorer)."""
    lock = _make_sealed_lock()
    lock_file = _save_lock_file(lock, tmp_path / "base.lock.yaml")

    res = cli_subprocess("diff", str(lock_file), str(lock_file))
    assert res.returncode == 0, res.stderr
    assert res.stderr == ""
    lowered = res.stdout.lower()
    for layer in ("model", "harness", "tools", "environment", "scorer"):
        assert layer in lowered, f"Missing layer {layer!r} in 5-layer summary card:\n{res.stdout}"
    assert "ok" in lowered


def test_t1_f10_02_diff_5_layer_card_maps_changed_warn_blocked_and_scorer_drift_states(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """T1-F10-02: [S1-04] 5-layer card maps CHANGED, WARN, BLOCKED, and SCORER_DRIFT badges."""
    base = _save_lock_file(_make_sealed_lock(), tmp_path / "base.lock.yaml")

    # 1) Benign upgrade + cosmetic NL typo -> CHANGED + WARN, Exit 0
    cand_warn = _save_lock_file(
        _make_sealed_lock(
            model_id="qwen2.5-coder:72b",
            harness_version="2.1.0",
            cpus=8.0,
            tool_desc="Query repository symbols, returning timestamps in UTC.",
        ),
        tmp_path / "cand_warn.lock.yaml",
    )
    res_warn = cli_runner("diff", str(base), str(cand_warn))
    assert res_warn.returncode == 0, res_warn.stderr
    out_warn = res_warn.stdout.upper()
    assert "3. TOOLS" in out_warn
    statuses = re.findall(
        r"Status:\s*(OK|CHANGED|WARN|BLOCKED|SCORER_DRIFT)",
        res_warn.stdout,
    )
    assert len(statuses) == 5, res_warn.stdout
    assert statuses[2] == "WARN", statuses
    assert "CHANGED" in out_warn

    # 2) Blocking MCP NL shift ("UTC" -> "local") -> Tools=BLOCKED, Exit 3
    cand_blocked = _save_lock_file(
        _make_sealed_lock(
            tool_desc="Query repository symbols and return timestamps in local.",
        ),
        tmp_path / "cand_blocked.lock.yaml",
    )
    res_blocked = cli_runner("diff", str(base), str(cand_blocked))
    assert res_blocked.returncode == 3
    out_blocked = res_blocked.stdout.upper()
    assert "TOOLS" in out_blocked
    assert "BLOCKED" in out_blocked

    # 3) Scorer drift -> Scorer=SCORER_DRIFT, Exit 3
    cand_scorer = _save_lock_file(
        _make_sealed_lock(scorer_code="assert 1 == 2\n"),
        tmp_path / "cand_scorer.lock.yaml",
    )
    res_scorer = cli_runner("diff", str(base), str(cand_scorer))
    assert res_scorer.returncode == 3
    out_scorer = res_scorer.stdout.upper()
    assert "SCORER" in out_scorer
    assert "SCORER_DRIFT" in out_scorer


def test_t1_f10_03_diff_json_preserves_lockdiff_schema_and_tool_env_axis(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T1-F10-03: --json and LockDiff.model_dump(mode='json') preserve Sprint 0 schema."""
    from keelci.manifest.lockfile import diff_locks

    base_lock = _make_sealed_lock()
    cand_lock = _make_sealed_lock(
        tool_desc="Query repository symbols and return timestamps in local."
    )
    base_path = _save_lock_file(base_lock, tmp_path / "base.lock.yaml")
    cand_path = _save_lock_file(cand_lock, tmp_path / "cand.lock.yaml")

    expected_keys = {
        "baseline_lock_sha256",
        "candidate_lock_sha256",
        "changed_axes",
        "model_changed",
        "harness_changed",
        "environment_changed",
        "scorer_drift_detected",
        "tool_contract_diffs",
        "field_changes",
        "recommended_exit_code",
    }
    api_dump = diff_locks(base_lock, cand_lock).model_dump(mode="json")
    assert set(api_dump.keys()) == expected_keys
    assert "TOOL_ENV" in api_dump["changed_axes"]
    assert api_dump["recommended_exit_code"] == 3

    res = cli_subprocess("diff", str(base_path), str(cand_path), "--json")
    assert res.returncode == 3
    assert res.stderr == ""
    parsed = json.loads(res.stdout)
    assert set(parsed.keys()) == expected_keys
    assert "TOOL_ENV" in parsed["changed_axes"]
    assert parsed["recommended_exit_code"] == 3


def test_t1_f10_04_diff_multi_axis_upgrade_card_and_3way_tool_table(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T1-F10-04: [S1-04] Multi-axis benign upgrade renders 5-layer card + 3-way tool table."""
    base_lock = _make_sealed_lock()
    cand_lock = _make_sealed_lock(
        model_id="qwen2.5-coder:72b",
        harness_version="2.2.0",
        cpus=8.0,
        tool_desc="Query repository symbols and emit UTC timestamps.",
    )
    base_path = _save_lock_file(base_lock, tmp_path / "base.lock.yaml")
    cand_path = _save_lock_file(cand_lock, tmp_path / "cand.lock.yaml")

    res = cli_subprocess("diff", str(base_path), str(cand_path))
    assert res.returncode == 0, res.stderr
    assert res.stderr == ""
    lowered = res.stdout.lower()
    for layer in ("model", "harness", "tools", "environment", "scorer"):
        assert layer in lowered
    assert "mcp://repo-search/query_symbols" in res.stdout


def test_t1_f10_05_diff_ansi_color_mode_enabled_with_force_color(
    tmp_path: Path,
    cli_color_runner: Callable[..., CliResult],
) -> None:
    """T1-F10-05: [S1-04] FORCE_COLOR=1 emits ANSI styling across the 5-layer summary card."""
    base = _save_lock_file(_make_sealed_lock(), tmp_path / "base.lock.yaml")
    cand = _save_lock_file(
        _make_sealed_lock(tool_desc="Query repository symbols in local timezone."),
        tmp_path / "cand.lock.yaml",
    )

    res = cli_color_runner("diff", str(base), str(cand))
    assert res.returncode == 3
    assert ANSI_RE.search(res.stdout) is not None, "Expected ANSI SGR codes under FORCE_COLOR=1"
    plain = ANSI_RE.sub("", res.stdout).lower()
    for layer in ("model", "harness", "tools", "environment", "scorer"):
        assert layer in plain
    assert "blocked" in plain


def test_t1_f10_06_diff_no_color_and_wide_columns_renders_clean_plain_text(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T1-F10-06: [S1-04] NO_COLOR=1 + COLUMNS=200 emits zero ANSI codes on 5-layer card."""
    base = _save_lock_file(_make_sealed_lock(), tmp_path / "base.lock.yaml")
    cand = _save_lock_file(
        _make_sealed_lock(model_id="qwen2.5-coder:72b"),
        tmp_path / "cand.lock.yaml",
    )

    res = cli_subprocess(
        "diff",
        str(base),
        str(cand),
        env={"NO_COLOR": "1", "TERM": "dumb", "COLUMNS": "200"},
    )
    assert res.returncode == 0, res.stderr
    assert res.stderr == ""
    assert ANSI_RE.search(res.stdout) is None
    assert ANSI_RE.search(res.stderr) is None
    lowered = res.stdout.lower()
    for layer in ("model", "harness", "tools", "environment", "scorer"):
        assert layer in lowered


# ---------------------------------------------------------------------------
# F11: Golden Probe Table & Rich Diagnostics (`keelci.cli.main`, `cli.ui`)
# ---------------------------------------------------------------------------


def test_t1_f11_01_diff_renders_golden_probe_status_table_for_sealed_probes(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T1-F11-01: [S1-04] Golden Probe table displays safe sealed probes and flags drift."""
    from keelci.manifest.probe_runner import FixtureProbeRunner, seal_lock_with_probes_sync
    from keelci.manifest.schema import ToolProbeSpec

    ro_probe = ToolProbeSpec(
        id="smoke_utc",
        mode="read_only_sandbox",
        args={"symbol": "HarnessLock"},
        volatile_jsonpaths=["$.meta.request_id"],
    )
    base_raw = _make_sealed_lock(probes=[ro_probe], read_only=True, destructive=False)
    base_sealed, _ = seal_lock_with_probes_sync(
        base_raw,
        FixtureProbeRunner(
            {
                "mcp://repo-search/query_symbols": {
                    "isError": False,
                    "structuredContent": {"price": 42, "meta": {"request_id": "r1"}},
                }
            }
        ),
    )
    cand_same, _ = seal_lock_with_probes_sync(
        base_raw,
        FixtureProbeRunner(
            {
                "mcp://repo-search/query_symbols": {
                    "isError": False,
                    "structuredContent": {"price": 99, "meta": {"request_id": "r2"}},
                }
            }
        ),
    )
    cand_drift, _ = seal_lock_with_probes_sync(
        base_raw,
        FixtureProbeRunner(
            {
                "mcp://repo-search/query_symbols": {
                    "isError": False,
                    "structuredContent": {"price": "$42", "meta": {"request_id": "r3"}},
                }
            }
        ),
    )

    base_p = _save_lock_file(base_sealed, tmp_path / "base.lock.yaml")
    same_p = _save_lock_file(cand_same, tmp_path / "same.lock.yaml")
    drift_p = _save_lock_file(cand_drift, tmp_path / "drift.lock.yaml")

    res_ok = cli_subprocess("diff", str(base_p), str(same_p))
    assert res_ok.returncode == 0, res_ok.stderr
    assert "probe" in res_ok.stdout.lower()
    assert "mcp://repo-search/query_symbols" in res_ok.stdout

    res_drift = cli_subprocess("diff", str(base_p), str(drift_p))
    assert res_drift.returncode == 3
    lowered_drift = res_drift.stdout.lower()
    assert "probe" in lowered_drift
    assert "critical_return_shape_drift" in lowered_drift


def test_t1_f11_02_lock_unsafe_mutating_probe_shows_blocked_diagnostics_and_exit_2(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T1-F11-02: [S1-04] UnsafeProbeError on mutating probe exits 2 with remediation panel."""
    ws = write_harbor_workspace(
        tmp_path / "ws",
        tools=[
            default_tool_definition(
                name="mcp://repo-ops/delete_file",
                annotations={"readOnlyHint": False, "destructiveHint": True},
                probes=[],
            )
        ],
    )
    probes_path = write_tool_probes_yaml(
        tmp_path,
        probes={
            "mcp://repo-ops/delete_file": [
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


def test_t1_f11_03_diff_exit_2_tampered_lockfile_renders_diagnostic_panel(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T1-F11-03: [S1-04] Tampered lockfile exits 2 with Rich remediation panel on stderr."""
    import yaml

    lock = _make_sealed_lock()
    tampered_path = _save_lock_file(lock, tmp_path / "tampered.lock.yaml")
    data = yaml.safe_load(tampered_path.read_text(encoding="utf-8"))
    data["environment"]["cpus"] = 99
    tampered_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    res = cli_subprocess("diff", str(tampered_path), str(tampered_path))
    assert res.returncode == 2
    assert res.stdout == ""
    assert "Traceback" not in res.stderr
    lowered = res.stderr.lower()
    assert "keelci lock" in lowered
    assert "integrity" in lowered or "sha256" in lowered or "tamper" in lowered


def test_t1_f11_04_diff_exit_3_mcp_contract_drift_renders_diagnostic_panel(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T1-F11-04: [S1-04] Blocking MCP drift exits 3 with actionable remediation guidance."""
    base = _save_lock_file(_make_sealed_lock(), tmp_path / "base.lock.yaml")
    cand = _save_lock_file(
        _make_sealed_lock(tool_desc="Query repository symbols and return timestamps in local."),
        tmp_path / "cand.lock.yaml",
    )

    res = cli_subprocess("diff", str(base), str(cand))
    assert res.returncode == 3
    lowered = (res.stdout + "\n" + res.stderr).lower()
    assert "keelci lock" in lowered or "--json" in lowered


def test_t1_f11_05_diff_exit_3_scorer_drift_renders_regrade_diagnostic_panel(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T1-F11-05: [S1-04] SCORER_DRIFT exits 3 with Rich panel advising $0 regrade."""
    base = _save_lock_file(_make_sealed_lock(scorer_code="assert 1 == 1\n"), tmp_path / "b.yaml")
    cand = _save_lock_file(_make_sealed_lock(scorer_code="assert 1 == 2\n"), tmp_path / "c.yaml")

    res = cli_subprocess("diff", str(base), str(cand))
    assert res.returncode == 3
    lowered = (res.stdout + "\n" + res.stderr).lower()
    assert "$0" in lowered or "regrade" in lowered


def test_t1_f11_06_diff_json_stdout_purity_across_exit_0_2_3(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T1-F11-06: keelci diff --json emits pure JSON (stderr=='') on 0/3, stderr on 2."""
    import yaml

    base = _save_lock_file(_make_sealed_lock(), tmp_path / "base.lock.yaml")
    cand_drift = _save_lock_file(
        _make_sealed_lock(tool_desc="Query repository symbols in local time."),
        tmp_path / "cand_drift.lock.yaml",
    )

    res_0 = cli_subprocess("diff", str(base), str(base), "--json")
    assert res_0.returncode == 0
    assert res_0.stderr == ""
    assert json.loads(res_0.stdout)["recommended_exit_code"] == 0

    res_3 = cli_subprocess("diff", str(base), str(cand_drift), "--json")
    assert res_3.returncode == 3
    assert res_3.stderr == ""
    assert json.loads(res_3.stdout)["recommended_exit_code"] == 3

    tampered = tmp_path / "tampered.lock.yaml"
    data = yaml.safe_load(base.read_text(encoding="utf-8"))
    data["model"]["model_id"] = "tampered-model"
    tampered.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    res_2 = cli_subprocess("diff", str(base), str(tampered), "--json")
    assert res_2.returncode == 2
    assert res_2.stdout == ""
    assert res_2.stderr.strip() != ""
    assert "Traceback" not in res_2.stderr
