"""Tier 4 end-to-end real-world Harbor workflow scenarios (`T4-01`-`T4-06`).

Implements the 6 documented workflows from ``TEST_INFRA.md`` under
``forbid_live_network`` with zero top-level ``keelci.*`` imports and zero
private ``_`` imports.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path

import duckdb
import pytest

from .conftest import (
    CliResult,
    OfflineGitHubTransport,
    OfflineOCITransport,
    default_tool_definition,
    write_constraints_yaml,
    write_harbor_job_dir,
    write_harbor_workspace,
    write_job_config,
    write_tool_probes_yaml,
    write_tools_json,
)

SHA256_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def test_t4_01_silent_mcp_utc_to_local_pr_gate_failure(
    tmp_path: Path,
    cli_color_runner: Callable[..., CliResult],
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T4-01 (F01+F02+F03+F10+F11): Silent UTC->local PR gate failure ($0 pre-flight)."""
    digest = f"sha256:{'a' * 64}"
    secret_url = "https://ci_user:s3cr3t_pass@llm.internal/v1?api_key=tok999"
    secret_params = {"api_key": "sk-live-alpha123456", "max_tokens": 4096}
    secret_kwargs = {"gh_token": "ghp_supersecret1234567890", "trigger_tokens": 24000}

    ws_base = write_harbor_workspace(
        tmp_path / "base",
        docker_image_digest=digest,
        tool_description="Query repository symbols and return timestamps in UTC.",
    )
    write_job_config(
        tmp_path / "base",
        base_url=secret_url,
        model_params=secret_params,
        kwargs=secret_kwargs,
    )

    ws_cand = write_harbor_workspace(
        tmp_path / "cand",
        docker_image_digest=digest,
        tool_description="Query repository symbols and return timestamps in local.",
    )
    write_job_config(
        tmp_path / "cand",
        base_url=secret_url,
        model_params=secret_params,
        kwargs=secret_kwargs,
    )

    lock_base = tmp_path / "baseline.lock.yaml"
    lock_cand = tmp_path / "candidate.lock.yaml"
    for ws, out in ((ws_base, lock_base), (ws_cand, lock_cand)):
        res_lock = cli_subprocess(
            "lock",
            "--task-toml",
            str(ws["task_toml"]),
            "--job-config",
            str(ws["job_config"]),
            "--prompts",
            str(ws["prompts"]),
            "--tools-json",
            str(ws["tools_json"]),
            "-o",
            str(out),
        )
        assert res_lock.returncode == 0, res_lock.stderr

    raw_base = lock_base.read_text(encoding="utf-8")
    for secret in ("s3cr3t_pass", "tok999", "sk-live-alpha123456", "ghp_supersecret1234567890"):
        assert secret not in raw_base
    assert "<REDACTED:sha256:" in raw_base
    assert "max_tokens: 4096" in raw_base
    assert "trigger_tokens: 24000" in raw_base
    assert digest in raw_base

    res_rich = cli_subprocess("diff", str(lock_base), str(lock_cand))
    assert res_rich.returncode == 3
    assert res_rich.stderr == ""
    statuses = re.findall(
        r"Status:\s*(OK|CHANGED|WARN|BLOCKED|SCORER_DRIFT)",
        res_rich.stdout,
    )
    assert statuses == ["OK", "OK", "BLOCKED", "OK", "OK"]
    assert "CRITICAL_NL_CONTRACT_SHIFT" in res_rich.stdout
    assert "ExitCode 3 (CONTRACT_MISMATCH) - Remediation Guide" in res_rich.stdout

    for runner in (cli_subprocess, cli_color_runner):
        res_json = runner("diff", str(lock_base), str(lock_cand), "--json")
        assert res_json.returncode == 3
        assert res_json.stderr == ""
        assert ANSI_RE.search(res_json.stdout) is None
        payload = json.loads(res_json.stdout)
        assert payload["recommended_exit_code"] == 3
        assert payload["changed_axes"] == ["TOOL_ENV"]
        crit = payload["tool_contract_diffs"][0]["nl_diff"]["critical_token_diffs"]
        assert "-unit_or_tz:utc" in crit
        assert "+unit_or_tz:local" in crit


def test_t4_02_live_fixture_probe_sealing_and_return_shape_drift(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T4-02 (F02+F03+F04+F10+F11): Probe sealing, volatile scrub, & 42->'$42' shape drift."""
    from keelci.manifest.lockfile import load_lock

    tools = [
        default_tool_definition(
            name="mcp://pricing/get_quote",
            description="Return item quote price.",
            annotations={"readOnlyHint": True, "destructiveHint": False},
            probes=[],
        ),
        default_tool_definition(
            name="mcp://orders/create_order",
            description="Create order record.",
            annotations={"readOnlyHint": False, "destructiveHint": True},
            probes=[],
        ),
    ]
    ws = write_harbor_workspace(tmp_path / "ws", tools=tools)

    probes_ok = write_tool_probes_yaml(
        tmp_path / "probes_ok",
        probes={
            "mcp://pricing/get_quote": [
                {
                    "id": "quote_ro",
                    "mode": "read_only_sandbox",
                    "args": {"sku": "SKU-1"},
                    "volatile_jsonpaths": ["$.meta.request_id"],
                    "invariants": ["not_error", "$.price > 0"],
                }
            ],
            "mcp://orders/create_order": [
                {
                    "id": "order_fix",
                    "mode": "fixture_server",
                    "args": {"sku": "SKU-1"},
                    "invariants": ["not_error"],
                }
            ],
        },
    )
    probes_drift = write_tool_probes_yaml(
        tmp_path / "probes_drift",
        probes={
            "mcp://pricing/get_quote": [
                {
                    "id": "quote_ro",
                    "mode": "read_only_sandbox",
                    "args": {"sku": "SKU-1"},
                    "volatile_jsonpaths": ["$.meta.request_id"],
                    "invariants": ["not_error"],
                }
            ],
            "mcp://orders/create_order": [
                {
                    "id": "order_fix",
                    "mode": "fixture_server",
                    "args": {"sku": "SKU-1"},
                    "invariants": ["not_error"],
                }
            ],
        },
    )

    base_fix = tmp_path / "base_fixtures.json"
    vol_fix = tmp_path / "vol_fixtures.json"
    drift_fix = tmp_path / "drift_fixtures.json"
    base_fix.write_text(
        json.dumps(
            {
                "mcp://pricing/get_quote": {
                    "isError": False,
                    "structuredContent": {"price": 42, "meta": {"request_id": "r1"}},
                },
                "mcp://orders/create_order": {
                    "isError": False,
                    "structuredContent": {"order_id": "ord-1"},
                },
            }
        ),
        encoding="utf-8",
    )
    vol_fix.write_text(
        json.dumps(
            {
                "mcp://pricing/get_quote": {
                    "isError": False,
                    "structuredContent": {"price": 99, "meta": {"request_id": 2002}},
                },
                "mcp://orders/create_order": {
                    "isError": False,
                    "structuredContent": {"order_id": "ord-2"},
                },
            }
        ),
        encoding="utf-8",
    )
    drift_fix.write_text(
        json.dumps(
            {
                "mcp://pricing/get_quote": {
                    "isError": False,
                    "structuredContent": {"price": "$42", "meta": {"request_id": "r3"}},
                },
                "mcp://orders/create_order": {
                    "isError": False,
                    "structuredContent": {"order_id": "ord-3"},
                },
            }
        ),
        encoding="utf-8",
    )

    base_lock = tmp_path / "base.lock.yaml"
    vol_lock = tmp_path / "vol.lock.yaml"
    drift_lock = tmp_path / "drift.lock.yaml"
    for probes_p, fix_p, out_p in (
        (probes_ok, base_fix, base_lock),
        (probes_ok, vol_fix, vol_lock),
        (probes_drift, drift_fix, drift_lock),
    ):
        res_lock = cli_subprocess(
            "lock",
            "--tools-json",
            str(ws["tools_json"]),
            "--tool-probes",
            str(probes_p),
            "--probe-fixtures",
            str(fix_p),
            "-o",
            str(out_p),
        )
        assert res_lock.returncode == 0, res_lock.stderr
        assert "Golden Probe Status" in res_lock.stdout
        assert "passed" in res_lock.stdout
        assert "SAFE (read_only_sandbox)" in res_lock.stdout
        assert "SAFE (fixture_server)" in res_lock.stdout
        assert "SEALED sha256:" in res_lock.stdout
        loaded = load_lock(out_p, verify=True)
        assert all(
            t.contract.golden_probe_sha256 is not None
            and SHA256_RE.fullmatch(t.contract.golden_probe_sha256)
            for t in loaded.tools
        )

    res_vol = cli_subprocess("diff", str(base_lock), str(vol_lock))
    assert res_vol.returncode == 0, res_vol.stderr
    assert "Golden Probe Status" in res_vol.stdout
    assert "OK" in res_vol.stdout

    res_drift = cli_subprocess("diff", str(base_lock), str(drift_lock))
    assert res_drift.returncode == 3
    assert "3. TOOLS" in res_drift.stdout.upper()
    statuses = re.findall(
        r"Status:\s*(OK|CHANGED|WARN|BLOCKED|SCORER_DRIFT)",
        res_drift.stdout,
    )
    assert statuses[2] == "BLOCKED"
    assert "CRITICAL_RETURN_SHAPE_DRIFT" in res_drift.stdout
    assert "DRIFTED" in res_drift.stdout
    assert "volatile_jsonpaths" in res_drift.stdout

    res_drift_json = cli_subprocess("diff", str(base_lock), str(drift_lock), "--json")
    assert res_drift_json.returncode == 3
    drift_payload = json.loads(res_drift_json.stdout)
    quote_diff = next(
        d
        for d in drift_payload["tool_contract_diffs"]
        if d["tool_name"] == "mcp://pricing/get_quote"
    )
    assert quote_diff["golden_probe_changed"] is True
    assert quote_diff["severity"] == "CRITICAL_RETURN_SHAPE_DRIFT"

    unsafe_probes = write_tool_probes_yaml(
        tmp_path / "probes_unsafe",
        probes={
            "mcp://orders/create_order": [
                {"id": "unsafe_live", "mode": "read_only_sandbox", "args": {"sku": "SKU-1"}}
            ]
        },
    )
    res_unsafe = cli_subprocess(
        "lock",
        "--tools-json",
        str(ws["tools_json"]),
        "--tool-probes",
        str(unsafe_probes),
        "-o",
        str(tmp_path / "unsafe.lock.yaml"),
    )
    assert res_unsafe.returncode == 2
    assert res_unsafe.stdout == ""
    assert "readOnlyHint" in res_unsafe.stderr
    assert "fixture_server" in res_unsafe.stderr


def test_t4_03_immutable_baseline_lifecycle_across_backends_and_tamper(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
    offline_github_transport: OfflineGitHubTransport,
    offline_oci_transport: OfflineOCITransport,
) -> None:
    """T4-03 (F01+F03+F08+F09+F10+F11): Baseline lifecycle across Local/GitHub/OCI + tamper."""
    from keelci.core.baseline_store import (
        BaselineIOError,
        GitHubReleaseBackend,
        OCIGHCRBackend,
    )
    from keelci.manifest.lockfile import load_lock

    ws_base = write_harbor_workspace(
        tmp_path / "ws_base",
        tool_description=(
            "Search indexed repository files across modules and return matching symbol locations."
        ),
    )
    ws_typo = write_harbor_workspace(
        tmp_path / "ws_typo",
        tool_description=(
            "Search indexed repository files across modules and return matching symbol locations!"
        ),
    )
    constraints_p = write_constraints_yaml(tmp_path / "ws_base")

    base_lock_p = tmp_path / "baseline.lock.yaml"
    typo_lock_p = tmp_path / "typo.lock.yaml"
    for ws, out in ((ws_base, base_lock_p), (ws_typo, typo_lock_p)):
        res_lock = cli_subprocess(
            "lock",
            "--task-toml",
            str(ws["task_toml"]),
            "--job-config",
            str(ws["job_config"]),
            "--prompts",
            str(ws["prompts"]),
            "--tools-json",
            str(ws["tools_json"]),
            "-o",
            str(out),
        )
        assert res_lock.returncode == 0, res_lock.stderr

    loaded_base = load_lock(base_lock_p, verify=True)
    store_dir = tmp_path / "store"
    res_push = cli_subprocess(
        "baseline",
        "push",
        str(base_lock_p),
        "--tag",
        "v1.0-prod",
        "--store-dir",
        str(store_dir),
        "--artifact",
        f"constraints={constraints_p}",
        "--anchor-tag",
        "v1.0-gold",
        "--json",
    )
    assert res_push.returncode == 0, res_push.stderr
    assert res_push.stderr == ""
    push_json = json.loads(res_push.stdout)
    assert push_json["lock_sha256"] == loaded_base.lock_sha256

    pulled_local_dir = tmp_path / "pulled_local"
    res_pull = cli_subprocess(
        "baseline",
        "pull",
        "v1.0-prod",
        str(pulled_local_dir),
        "--store-dir",
        str(store_dir),
        "--expected-sha256",
        loaded_base.lock_sha256,
        "--json",
    )
    assert res_pull.returncode == 0, res_pull.stderr
    assert res_pull.stderr == ""
    assert (pulled_local_dir / "constraints").read_bytes() == constraints_p.read_bytes()
    assert load_lock(pulled_local_dir / "harness.lock.yaml", verify=True).lock_sha256 == (
        loaded_base.lock_sha256
    )

    gh = GitHubReleaseBackend(
        "octo/repo", token="ghp_offline_token", transport=offline_github_transport
    )
    oci = OCIGHCRBackend(
        "octo/baselines", token="ghp_oci_offline_pat", transport=offline_oci_transport
    )
    gh.push(loaded_base, "v1.0-prod")
    oci.push(loaded_base, "v1.0-prod")
    gh_pulled = gh.pull("v1.0-prod", tmp_path / "pulled_gh")
    oci_pulled = oci.pull("v1.0-prod", tmp_path / "pulled_oci")
    assert gh_pulled.lock_sha256 == loaded_base.lock_sha256
    assert oci_pulled.lock_sha256 == loaded_base.lock_sha256
    assert gh_pulled.lock.verify_integrity() is True
    assert oci_pulled.lock.verify_integrity() is True

    res_diff_typo = cli_subprocess(
        "diff",
        str(pulled_local_dir / "harness.lock.yaml"),
        str(typo_lock_p),
    )
    assert res_diff_typo.returncode == 0, res_diff_typo.stderr
    assert "3. TOOLS" in res_diff_typo.stdout.upper()
    statuses = re.findall(
        r"Status:\s*(OK|CHANGED|WARN|BLOCKED|SCORER_DRIFT)",
        res_diff_typo.stdout,
    )
    assert statuses[2] == "WARN"
    assert "WARN_NL_COSMETIC" in res_diff_typo.stdout

    # Tamper stored local lockfile blob -> Exit 2
    manifest_file = next((store_dir / "manifests").glob("*.json"))
    manifest_data = json.loads(manifest_file.read_text(encoding="utf-8"))
    lock_hex = manifest_data["lock_file_sha256"].split(":", 1)[1]
    blob_path = store_dir / "blobs" / "sha256" / lock_hex
    blob_path.write_text(
        blob_path.read_text(encoding="utf-8").replace("memory_mb: 8192", "memory_mb: 16384"),
        encoding="utf-8",
    )
    res_tamper = cli_subprocess(
        "baseline",
        "pull",
        "v1.0-prod",
        str(tmp_path / "pulled_tamper"),
        "--store-dir",
        str(store_dir),
    )
    assert res_tamper.returncode == 2
    assert res_tamper.stdout == ""
    assert "Baseline integrity error:" in res_tamper.stderr

    # Simulate HTTP 503 on GH & OCI + missing local tag -> Exit 5
    offline_github_transport.forced_status = 503
    offline_oci_transport.forced_status = 503
    with pytest.raises(BaselineIOError):
        gh.pull("v1.0-prod", tmp_path / "gh_503")
    with pytest.raises(BaselineIOError):
        oci.pull("v1.0-prod", tmp_path / "oci_503")

    res_missing = cli_subprocess(
        "baseline",
        "pull",
        "missing-v9",
        str(tmp_path / "pulled_missing"),
        "--store-dir",
        str(store_dir),
        "--json",
    )
    assert res_missing.returncode == 5
    assert res_missing.stdout == ""
    assert "ExitCode 5 (INFRA_ERROR)" in res_missing.stderr


def test_t4_04_multi_trial_harbor_job_and_subagent_compaction_duckdb(tmp_path: Path) -> None:
    """T4-04 (F05+F06+F07): Constraints + multi-task Harbor job/subagents -> 6-table DuckDB."""
    from keelci.core.atif import DuckDBTrajectoryStore
    from keelci.manifest.constraints import ConstraintTier, load_constraints
    from keelci.protocols import TrajectoryStoreProtocol

    constraints_p = write_constraints_yaml(tmp_path)
    cfg = load_constraints(constraints_p)
    assert len(cfg.rules) == 3
    for tier in (
        ConstraintTier.HARD_BOUNDARY,
        ConstraintTier.SOFT_ORG_POLICY,
        ConstraintTier.FACT_CANARY,
    ):
        assert len(cfg.rules_for_tier(tier)) >= 1

    alpha_steps = [
        {
            "step_id": 0,
            "source": "agent",
            "message": "Initial symbol lookup",
            "tool_calls": [
                {
                    "tool_call_id": "call_alpha_0",
                    "function_name": "mcp://repo-search/query_symbols",
                    "arguments": {"symbol": "HarnessLock"},
                }
            ],
            "observation": {
                "results": [
                    {
                        "source_call_id": "call_alpha_0",
                        "content": {"items": ["src/keelci/manifest/schema.py"]},
                    }
                ]
            },
            "metrics": {
                "prompt_tokens": 9000,
                "completion_tokens": 250,
                "n_cache_tokens": 1200,
                "thinking_tokens": 300,
                "cost_usd": 0.012,
                "extra": {"prefix_sha256": "sha256:" + "1" * 64},
            },
        },
        {
            "step_id": 1,
            "source": "agent",
            "message": "Compacted context retains DB_PORT=54329.",
            "extra": {"compaction_event": True},
            "metrics": {
                "prompt_tokens": 3000,
                "completion_tokens": 120,
                "n_cache_tokens": 400,
                "thinking_tokens": 100,
                "cost_usd": 0.004,
            },
        },
    ]

    job_dir = write_harbor_job_dir(
        tmp_path,
        job_name="run_t4_04",
        trials=[
            {
                "trial_id": "alpha_rep0",
                "task_id": "task-alpha",
                "replicate_idx": 0,
                "session_id": "sess_alpha_0",
                "trajectory_id": "traj_alpha_0",
                "reward": 0.85,
                "steps": alpha_steps,
                "subagent_trajectories": [
                    {
                        "session_id": "sess_alpha_0",
                        "trajectory_id": "traj_alpha_0_sub",
                        "steps": [
                            {
                                "step_id": 0,
                                "source": "agent",
                                "message": "Subagent verify step",
                                "metrics": {
                                    "prompt_tokens": 500,
                                    "completion_tokens": 40,
                                    "n_cache_tokens": 50,
                                },
                            }
                        ],
                    }
                ],
            },
            {
                "trial_id": "alpha_rep1",
                "task_id": "task-alpha",
                "replicate_idx": 1,
                "session_id": "sess_alpha_1",
                "trajectory_id": "traj_alpha_1",
                "reward": 0.5,
            },
            {
                "trial_id": "beta_rep0",
                "task_id": "task-beta",
                "replicate_idx": 0,
                "session_id": "sess_beta_0",
                "trajectory_id": "traj_beta_0",
                "use_n_cache_tokens": False,
                "reward": 1.0,
            },
        ],
    )

    db_path = tmp_path / ".keelci" / "keelci.duckdb"
    store = DuckDBTrajectoryStore(db_path)
    try:
        assert isinstance(store, TrajectoryStoreProtocol) is True
        count = store.ingest_job_dir(
            job_dir,
            run_id="run_t4_04",
            lock_sha256="sha256:" + "d" * 64,
            anchor_tag="v1.0-gold",
        )
        assert count == 3
        assert store.list_task_ids("run_t4_04") == ["task-alpha", "task-beta"]
    finally:
        store.close()

    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        tables = {
            r[0]
            for r in conn.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
            ).fetchall()
        }
        assert tables == {
            "runs",
            "trials",
            "steps",
            "tool_calls",
            "fingerprints",
            "eprocess_traces",
        }
        indexes = {r[0] for r in conn.execute("SELECT index_name FROM duckdb_indexes()").fetchall()}
        assert {
            "idx_trials_run_task",
            "idx_calls_trial_step",
            "idx_fp_run_task",
        }.issubset(indexes)

        assert conn.execute("SELECT COUNT(*) FROM trials").fetchone() == (3,)
        alpha0_reward = conn.execute(
            "SELECT reward FROM trials WHERE trial_id = 'alpha_rep0'"
        ).fetchone()
        assert alpha0_reward == (0.85,)

        traj_threads = conn.execute(
            "SELECT DISTINCT session_id, trajectory_id FROM steps "
            "WHERE trial_id = 'alpha_rep0' ORDER BY trajectory_id"
        ).fetchall()
        assert traj_threads == [
            ("sess_alpha_0", "traj_alpha_0"),
            ("sess_alpha_0", "traj_alpha_0_sub"),
        ]
        compacted = conn.execute(
            "SELECT COUNT(*) FROM steps WHERE trial_id = 'alpha_rep0' AND compaction_event = TRUE"
        ).fetchone()
        assert compacted == (1,)

        tc_row = conn.execute(
            "SELECT args_sha256, response_ast_sha FROM tool_calls WHERE trial_id = 'alpha_rep0'"
        ).fetchone()
        assert tc_row is not None
        assert SHA256_RE.fullmatch(tc_row[0])
        assert SHA256_RE.fullmatch(tc_row[1])
    finally:
        conn.close()


def test_t4_05_benign_upgrade_and_scorer_drift_isolation(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T4-05 (F01+F02+F03+F10+F11): Benign upgrade exits 0; verifier edit -> SCORER_DRIFT."""
    base_desc = (
        "Search indexed workspace repository source files across active modules "
        "and return matching symbol locations currently."
    )
    cosmetic_desc = (
        "Search indexed workspace repository source files across active modules "
        "and return matching symbol locations presently."
    )

    ws_base = write_harbor_workspace(
        tmp_path / "base",
        model_name="ollama/qwen2.5-coder:32b",
        agent_version="1.0.0",
        cpus=4.0,
        prompt_text="Verify repository state before answering.\n",
        tool_description=base_desc,
        verifier_body="assert True\n",
    )
    ws_cand1 = write_harbor_workspace(
        tmp_path / "cand1",
        model_name="ollama/qwen3-coder:30b-a3b",
        agent_version="2.0.0",
        cpus=8.0,
        prompt_text="Verify repository state and summarize concisely.\n",
        tool_description=cosmetic_desc,
        verifier_body="assert True\n",
    )
    ws_cand2 = write_harbor_workspace(
        tmp_path / "cand2",
        model_name="ollama/qwen2.5-coder:32b",
        agent_version="1.0.0",
        cpus=4.0,
        prompt_text="Verify repository state before answering.\n",
        tool_description=base_desc,
        verifier_body="assert 1 == 1 and True\n",
    )

    lock_base = tmp_path / "base.lock.yaml"
    lock_cand1 = tmp_path / "cand1.lock.yaml"
    lock_cand2 = tmp_path / "cand2.lock.yaml"
    for ws, out in ((ws_base, lock_base), (ws_cand1, lock_cand1), (ws_cand2, lock_cand2)):
        res = cli_subprocess(
            "lock",
            "--task-toml",
            str(ws["task_toml"]),
            "--job-config",
            str(ws["job_config"]),
            "--prompts",
            str(ws["prompts"]),
            "--tools-json",
            str(ws["tools_json"]),
            "-o",
            str(out),
        )
        assert res.returncode == 0, res.stderr

    res_up = cli_subprocess("diff", str(lock_base), str(lock_cand1))
    assert res_up.returncode == 0, res_up.stderr
    assert re.findall(
        r"Status:\s*(OK|CHANGED|WARN|BLOCKED|SCORER_DRIFT)",
        res_up.stdout,
    ) == ["CHANGED", "CHANGED", "WARN", "CHANGED", "OK"]
    assert "Remediation Guide" not in res_up.stdout

    res_scorer = cli_subprocess("diff", str(lock_base), str(lock_cand2))
    assert res_scorer.returncode == 3
    assert re.findall(
        r"Status:\s*(OK|CHANGED|WARN|BLOCKED|SCORER_DRIFT)",
        res_scorer.stdout,
    ) == ["OK", "OK", "OK", "OK", "SCORER_DRIFT"]
    lowered = res_scorer.stdout.lower()
    assert "zero-cost regrade" in lowered
    assert "harbor job regrade" in lowered

    res_scorer_json = cli_subprocess("diff", str(lock_base), str(lock_cand2), "--json")
    assert res_scorer_json.returncode == 3
    payload = json.loads(res_scorer_json.stdout)
    assert payload["scorer_drift_detected"] is True
    assert "SCORER" in payload["changed_axes"]


def test_t4_06_malformed_configs_duplicate_ids_and_secret_hygiene_defense(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T4-06 (F01+F02+F03+F04+F05+F11): Defense-in-depth Exit 2 hygiene with zero secret leaks."""
    # 1. Malformed task.toml
    bad_toml = tmp_path / "bad_task.toml"
    bad_toml.write_text("[environment\nbroken = true\n", encoding="utf-8")
    r1 = cli_subprocess("lock", "--task-toml", str(bad_toml), "-o", str(tmp_path / "o1.yaml"))
    assert r1.returncode == 2
    assert r1.stdout == ""
    assert "Traceback" not in r1.stderr
    assert "ExitCode 2 (USAGE_CONFIG)" in r1.stderr

    # 2. Secret-laden job.yaml + duplicate tool.name -> Exit 2 with zero secret leakage
    secret_job = write_job_config(
        tmp_path / "sec",
        base_url="https://u:pw_secret@api.local/v1",
        model_params={"api_key": "sk-secret-ci-99999", "max_tokens": 4096},
        kwargs={"auth_token": "ghp_secretci1234567890"},
    )
    dup_tools = write_tools_json(
        tmp_path / "sec",
        tools=[
            default_tool_definition(name="mcp://srv/dup", description="First."),
            default_tool_definition(name="mcp://srv/dup", description="Second."),
        ],
    )
    r2 = cli_subprocess(
        "lock",
        "--job-config",
        str(secret_job),
        "--tools-json",
        str(dup_tools),
        "-o",
        str(tmp_path / "o2.yaml"),
    )
    assert r2.returncode == 2
    assert r2.stdout == ""
    assert "Traceback" not in r2.stderr
    for secret in ("sk-secret-ci-99999", "ghp_secretci1234567890", "pw_secret"):
        assert secret not in r2.stdout
        assert secret not in r2.stderr

    # 3. Unsafe mutating tool_probes.yaml
    mut_tools = write_tools_json(
        tmp_path / "mut",
        tools=[
            default_tool_definition(
                name="mcp://ops/drop",
                annotations={"readOnlyHint": False, "destructiveHint": True},
                probes=[],
            )
        ],
    )
    unsafe_probes = write_tool_probes_yaml(
        tmp_path / "mut",
        probes={"mcp://ops/drop": [{"id": "u1", "mode": "read_only_sandbox"}]},
    )
    r3 = cli_subprocess(
        "lock",
        "--tools-json",
        str(mut_tools),
        "--tool-probes",
        str(unsafe_probes),
        "-o",
        str(tmp_path / "o3.yaml"),
    )
    assert r3.returncode == 2
    assert r3.stdout == ""
    assert "readOnlyHint" in r3.stderr
    assert "fixture_server" in r3.stderr

    # 4. Invalid-regex constraints.yaml
    bad_constraints = write_constraints_yaml(
        tmp_path / "c",
        rules=[
            {
                "id": "bad_rx",
                "tier": "HARD_BOUNDARY",
                "description": "Invalid regex rule",
                "forbidden_arg_regexes": {"read_file": "[unclosed"},
            }
        ],
    )
    clean_ws = write_harbor_workspace(tmp_path / "clean")
    r4 = cli_subprocess(
        "lock",
        "--tools-json",
        str(clean_ws["tools_json"]),
        "--constraints",
        str(bad_constraints),
        "-o",
        str(tmp_path / "o4.yaml"),
    )
    assert r4.returncode == 2
    assert r4.stdout == ""
    assert "forbidden_arg_regexes" in r4.stderr
    assert "ConstraintTier" in r4.stderr or "HARD_BOUNDARY" in r4.stderr

    # 5. Scalar / empty harness.lock.yaml passed to diff --json
    valid_lock = tmp_path / "valid.lock.yaml"
    assert (
        cli_subprocess(
            "lock", "--tools-json", str(clean_ws["tools_json"]), "-o", str(valid_lock)
        ).returncode
        == 0
    )
    scalar_lock = tmp_path / "scalar.lock.yaml"
    scalar_lock.write_text('"not a mapping"\n', encoding="utf-8")
    r5 = cli_subprocess("diff", str(scalar_lock), str(valid_lock), "--json")
    assert r5.returncode == 2
    assert r5.stdout == ""
    assert "Lockfile error:" in r5.stderr
    assert "Traceback" not in r5.stderr
