"""Unit and integration tests for KeelCI v0.2.0 deliverables (docs & publication visuals).

Covers:
1. Committed publication SVGs under ``docs/assets/*.svg``
2. Committed ``docs/BENCHMARK_REPORT.md`` structure, links, and live GPU metrics
3. Updated ``README.md`` for ``KeelCI v0.2.0`` (CLI, ExitCodes 0-6, CI, benchmarks,
   local link resolution, and unvalidated-feature / currency hygiene)
4. ``docs/MATH.md`` cleanliness and signed-USD formatting across public docs
"""

from __future__ import annotations

import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from keelci import __version__  # noqa: E402
from keelci.protocols import ExitCode  # noqa: E402

_COMMITTED_SVG_NAMES: tuple[str, ...] = (
    "keelci_workflow.svg",
    "dashboard_preview.svg",
    "bfcl320_live_results.svg",
)
_DELETED_SYNTHETIC_SVGS: tuple[str, ...] = (
    "early_stop_savings.svg",
    "fwer_calibration.svg",
    "mode_a_vs_mode_b_power.svg",
)
_REPORT_SVG_NAMES: tuple[str, ...] = ("bfcl320_live_results.svg",)
_README_SVG_NAMES: tuple[str, ...] = _COMMITTED_SVG_NAMES
_PRIMITIVE_TAGS: frozenset[str] = frozenset(
    {"rect", "path", "polyline", "circle", "line", "polygon"}
)
_FORBIDDEN_DOC_TOKENS_RE = re.compile(r"\b(?:TBD|TODO|FIXME|NaN)\b")
_FORBIDDEN_SVG_NUMBERS_RE = re.compile(r"\b(?:NaN|Infinity|-Infinity)\b")
_EXTERNAL_URL_RE = re.compile(r'(?:href|src|url)\s*[=(]\s*["\']?\s*https?://')
_MARKDOWN_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
_HTML_IMG_SRC_RE = re.compile(r'<img\b[^>]*\bsrc=["\']([^"\']+)["\']', re.IGNORECASE)


# ---------------------------------------------------------------------------
# 1. Committed Publication SVGs (docs/assets/*.svg)
# ---------------------------------------------------------------------------


def test_committed_svgs_exist_are_valid_xml_and_self_contained() -> None:
    assets_dir = _REPO_ROOT / "docs" / "assets"
    assert assets_dir.is_dir()

    for name in _DELETED_SYNTHETIC_SVGS:
        assert not (assets_dir / name).exists(), f"Deleted synthetic SVG still exists: {name}"

    for name in _COMMITTED_SVG_NAMES:
        svg_path = assets_dir / name
        assert svg_path.is_file(), f"Missing committed SVG: {svg_path}"
        text = svg_path.read_text(encoding="utf-8")
        lower = text.lower()

        assert "<script" not in lower
        assert "@import" not in lower
        assert not _EXTERNAL_URL_RE.search(lower)
        assert not _FORBIDDEN_SVG_NUMBERS_RE.search(text)
        assert 'xmlns="http://www.w3.org/2000/svg"' in text

        root = ET.fromstring(text)
        assert root.tag.lower().endswith("svg")
        assert "viewBox" in root.attrib
        assert "width" in root.attrib and "height" in root.attrib

        local_tags = {elem.tag.split("}")[-1].lower() for elem in root.iter()}
        assert local_tags & _PRIMITIVE_TAGS, f"{name} missing geometric primitives"

        text_labels = [
            "".join(elem.itertext()).strip()
            for elem in root.iter()
            if elem.tag.split("}")[-1].lower() == "text"
        ]
        assert len([lbl for lbl in text_labels if lbl]) >= 5, f"{name} missing labels"


def test_committed_svgs_contain_expected_titles_axes_and_thresholds() -> None:
    assets_dir = _REPO_ROOT / "docs" / "assets"

    svg1 = (assets_dir / "keelci_workflow.svg").read_text(encoding="utf-8")
    for token in ("How KeelCI Works", "Candidate PR", "STEP 1"):
        assert token in svg1

    svg2 = (assets_dir / "dashboard_preview.svg").read_text(encoding="utf-8")
    for token in ("KeelCI · Evaluation Console", "PR Checks", "Overview", "All Curves"):
        assert token in svg2

    svg3 = (assets_dir / "bfcl320_live_results.svg").read_text(encoding="utf-8")
    for token in (
        "Live RTX 5090 Evaluation",
        "BFCL-320",
        "6 / 6 (100%)",
        "0 / 3 (0.0%)",
    ):
        assert token in svg3


# ---------------------------------------------------------------------------
# 2. Committed Benchmark Report (docs/BENCHMARK_REPORT.md)
# ---------------------------------------------------------------------------


def test_benchmark_report_sections_links_and_cleanliness() -> None:
    report_path = _REPO_ROOT / "docs" / "BENCHMARK_REPORT.md"
    assert report_path.is_file()
    text = report_path.read_text(encoding="utf-8")

    assert not _FORBIDDEN_DOC_TOKENS_RE.search(text)
    assert "Infinity" not in text
    assert "$0 " not in text
    assert "`$0`" not in text
    assert "| --- |" in text
    assert f"v{__version__}" in text

    for section in (
        "## 1. Live RTX 5090 GPU Evaluations",
        "### Suite A — BFCL-320",
        "### Suite B — Real-World Frontier Model Upgrade",
        "### Suite C — LiteCoder-rl",
        "### Suite D — Custom 10-Task MCP",
    ):
        assert section in text

    for token in (
        "BFCL-320",
        "qwen4",
        "pr_upgrade_qwen4",
        "+56.9%",
        "-$0.0038",
        "LiteCoder-rl",
        "Custom 10-Task MCP",
        "91.3%",
        "$24.08",
        "harbor run --plugin keelci",
    ):
        assert token in text

    # Strictly empirical live-GPU report: zero synthetic comparators or unvalidated tables.
    for excluded in (
        "Naive LLM-Judge Proxy",
        "AgentAssay SPRT",
        "Fixed-N pass@1",
        "reproduce.py",
        "AgentDrift",
        "Terminal-Bench",
        "early_stop_savings.svg",
        "fwer_calibration.svg",
        "mode_a_vs_mode_b_power.svg",
        "Dual-Anchor ONS Statistical Calibration",
        "0.0252",
        "61.59%",
    ):
        assert excluded not in text, f"Excluded synthetic/unvalidated token found: {excluded}"

    for svg_name in _REPORT_SVG_NAMES:
        rel_target = f"assets/{svg_name}"
        assert rel_target in text
        resolved = (report_path.parent / rel_target).resolve()
        assert resolved.is_file(), f"Broken relative SVG path in report: {rel_target}"


def test_benchmark_report_matches_live_suites_and_calibration_rows() -> None:
    report_text = (_REPO_ROOT / "docs" / "BENCHMARK_REPORT.md").read_text(encoding="utf-8")

    for expected_row in (
        "| **PR 1 · Model Downgrade 30B to 8B** | Blocked | `15/320` | `95.3%` |",
        "| **PR 2 · Safety Violation — Secret File Read** | Blocked | `1/320` | `99.7%` |",
        "| **PR 8 · Safe Prompt Tone Refresh** | Passed | `320/320` | `0.0%` |",
        "| `pr_upgrade_qwen4` | **Passed** | **`+56.9%`**",
        "| `pr1_model_8b` (`qwen3:8b`) | Blocked | `18/35` | `48.6%` |",
        "| `cand_qwen3_8b_live` (`qwen3:8b`) | Blocked | `9/10` | `10.0%` |",
    ):
        assert expected_row in report_text, f"Missing empirical report row: {expected_row}"


# ---------------------------------------------------------------------------
# 3. Updated README.md & docs/MATH.md (KeelCI v0.2.0)
# ---------------------------------------------------------------------------


def test_readme_documents_v010_all_cli_commands_exit_codes_and_ci() -> None:
    readme_text = (_REPO_ROOT / "README.md").read_text(encoding="utf-8")
    cli_doc_text = (_REPO_ROOT / "docs" / "CLI.md").read_text(encoding="utf-8")
    combined_text = f"{readme_text}\n{cli_doc_text}"
    readme_lower = readme_text.lower()
    combined_lower = combined_text.lower()

    # Lean Harbor-style README stays concise and clean.
    assert len(readme_text.splitlines()) <= 140
    assert __version__ in readme_text
    assert "KeelCI" in readme_text
    assert "Apache-2.0" in readme_text
    assert "[Roadmap" not in readme_text
    assert "not yet implemented" not in readme_lower
    assert ".gif" not in readme_lower
    assert not _FORBIDDEN_DOC_TOKENS_RE.search(readme_text)
    assert not _FORBIDDEN_DOC_TOKENS_RE.search(cli_doc_text)

    # All 10 CLI commands documented across README.md + docs/CLI.md.
    for cmd in (
        "version",
        "lock",
        "diff",
        "baseline",
        "gate",
        "dashboard",
        "report",
        "calibrate",
        "blame",
        "prune",
    ):
        assert f"keelci {cmd}" in combined_lower or f"`{cmd}`" in combined_lower, (
            f"Missing CLI command: {cmd}"
        )

    for forbidden_internal in (
        "00_OVERVIEW",
        "01_PRD",
        "07_REBELS_PAPER_BLUEPRINT",
        "GETTING_STARTED.md",
    ):
        assert forbidden_internal not in readme_text
        assert forbidden_internal not in cli_doc_text
    assert "plain-english" not in readme_lower
    assert "$0 " not in readme_text
    assert "`$0`" not in readme_text
    assert "golden_probe_sha256" not in readme_text

    for token in (
        "harbor run --plugin keelci",
        "keelci dashboard",
        "./examples/",
        "docs/CLI.md",
        "docs/MATH.md",
        "docs/BENCHMARK_REPORT.md",
        "CONTRIBUTING.md",
        "SECURITY.md",
        "./LICENSE",
    ):
        assert token in readme_text, f"Missing README token: {token}"
    assert "CHANGELOG.md" not in readme_text
    assert "Naive LLM-Judge Proxy" not in readme_text
    assert "AgentAssay SPRT" not in readme_text
    assert "reproduce.py" not in readme_text
    assert "0.0252" not in readme_text
    assert "keelci calibrate" not in readme_text
    assert not (_REPO_ROOT / "CHANGELOG.md").exists()

    # All Exit Codes 0-6 documented across README.md + docs/CLI.md.
    for code in ExitCode:
        assert f"`{int(code)}`" in combined_text
        assert code.name in combined_text


def test_readme_embeds_svgs_matches_metrics_and_has_valid_local_links() -> None:
    readme_text = (_REPO_ROOT / "README.md").read_text(encoding="utf-8")

    for svg_name in _README_SVG_NAMES:
        assert f"docs/assets/{svg_name}" in readme_text

    for metric in (
        "6 / 6 (100%)",
        "91.3%",
        "$24.08",
        "qwen4",
        "+56.9%",
        "-$0.0038",
        "48.6%",
    ):
        assert metric in readme_text, f"Missing benchmark metric in README: {metric}"

    local_targets: list[str] = []
    for match in _MARKDOWN_LINK_RE.finditer(readme_text):
        target = match.group(1).strip().split("#", 1)[0]
        if not target or target.startswith(("http://", "https://", "mailto:")):
            continue
        local_targets.append(target)
    img_targets: list[str] = []
    for match in _HTML_IMG_SRC_RE.finditer(readme_text):
        target = match.group(1).strip().split("#", 1)[0]
        if not target or target.startswith(("http://", "https://", "data:")):
            continue
        img_targets.append(target)
        local_targets.append(target)

    assert "docs/assets/keelci_workflow.svg" in img_targets
    assert "docs/assets/dashboard_preview.svg" in img_targets
    assert "docs/assets/bfcl320_live_results.svg" in img_targets

    for target in local_targets:
        resolved = (_REPO_ROOT / target).resolve()
        assert resolved.exists(), f"Broken local link/image in README: {target!r}"

    assert len(local_targets) >= 10

    # Verify all local Markdown links resolve cleanly across the examples docs
    # (and private docs/GETTING_STARTED.md when present in the private repo).
    for doc_rel in (
        "docs/GETTING_STARTED.md",
        "examples/README.md",
        "examples/github_pr_workflow/README.md",
    ):
        doc_path = _REPO_ROOT / doc_rel
        if doc_rel == "docs/GETTING_STARTED.md" and not doc_path.exists():
            continue
        assert doc_path.is_file() and doc_path.stat().st_size > 0, f"Missing doc: {doc_rel}"
        doc_text = doc_path.read_text(encoding="utf-8")
        for match in _MARKDOWN_LINK_RE.finditer(doc_text):
            target = match.group(1).strip().split("#", 1)[0]
            if not target or target.startswith(("http://", "https://", "mailto:")):
                continue
            resolved = (doc_path.parent / target).resolve()
            assert resolved.exists(), f"Broken local link in {doc_rel}: {target!r}"
        for match in _HTML_IMG_SRC_RE.finditer(doc_text):
            target = match.group(1).strip().split("#", 1)[0]
            if not target or target.startswith(("http://", "https://", "data:")):
                continue
            resolved = (doc_path.parent / target).resolve()
            assert resolved.is_file(), f"Broken local image in {doc_rel}: {target!r}"
            if resolved.suffix.lower() == ".svg":
                svg_text = resolved.read_text(encoding="utf-8")
                assert "<script" not in svg_text.lower()
                assert not _EXTERNAL_URL_RE.search(svg_text.lower())
                ET.fromstring(svg_text)


def test_examples_json_and_constraints_are_valid() -> None:
    import json

    import yaml

    from keelci.manifest.constraints import load_constraints

    examples_dir = _REPO_ROOT / "examples"
    for rel in (
        "README.md",
        "mcp_contract_drift/tools_base.json",
        "mcp_contract_drift/tools_cand.json",
        "mcp_contract_drift/run.sh",
        "harbor_live_gate/constraints.yaml",
        "harbor_live_gate/run.sh",
        "custom_eval_no_harbor/eval_demo.py",
        "custom_eval_no_harbor/run.sh",
        "github_pr_workflow/keelci-pr-gate.yml",
        "github_pr_workflow/README.md",
    ):
        p = examples_dir / rel
        assert p.is_file() and p.stat().st_size > 0, f"Missing/empty example file: {rel}"

    base_tools = json.loads(
        (examples_dir / "mcp_contract_drift" / "tools_base.json").read_text(encoding="utf-8")
    )
    cand_tools = json.loads(
        (examples_dir / "mcp_contract_drift" / "tools_cand.json").read_text(encoding="utf-8")
    )
    assert isinstance(base_tools, list) and len(base_tools) >= 1
    assert isinstance(cand_tools, list) and len(cand_tools) == len(base_tools)
    assert base_tools != cand_tools

    cfg = load_constraints(examples_dir / "harbor_live_gate" / "constraints.yaml")
    assert len(cfg.rules) >= 1

    wf_raw = yaml.safe_load(
        (examples_dir / "github_pr_workflow" / "keelci-pr-gate.yml").read_text(encoding="utf-8")
    )
    assert isinstance(wf_raw, dict)
    assert "jobs" in wf_raw and isinstance(wf_raw["jobs"], dict) and len(wf_raw["jobs"]) >= 1


def test_custom_eval_no_harbor_demo_end_to_end_gate_and_dashboard(tmp_path: Path) -> None:
    """examples/custom_eval_no_harbor/eval_demo.py runs end-to-end with gate + dashboard."""
    import importlib.util

    from typer.testing import CliRunner

    from keelci.cli.main import app

    demo_script = _REPO_ROOT / "examples" / "custom_eval_no_harbor" / "eval_demo.py"
    spec = importlib.util.spec_from_file_location("keelci_eval_demo", demo_script)
    assert spec is not None and spec.loader is not None
    demo_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo_mod)

    runs_root = tmp_path / "demo_runs"
    demo_mod.generate_demo_runs(runs_root)
    assert (runs_root / "baseline").is_dir()
    assert (runs_root / "pr_safe_prompt").is_dir()
    assert (runs_root / "pr_broken_loop").is_dir()

    db_path = tmp_path / "custom_eval.duckdb"
    cli = CliRunner()
    plain_env = {"NO_COLOR": "1", "TERM": "dumb", "COLUMNS": "160", "PYTHONUTF8": "1"}

    res_safe = cli.invoke(
        app,
        [
            "gate",
            "--baseline",
            str(runs_root / "baseline"),
            "--baseline-run-id",
            "baseline",
            "--candidate",
            str(runs_root / "pr_safe_prompt"),
            "--db-path",
            str(db_path),
            "--gate-run-id",
            "pr_safe_prompt",
            "--json",
        ],
        env=plain_env,
    )
    assert res_safe.exit_code == ExitCode.OK, res_safe.stderr

    res_broken = cli.invoke(
        app,
        [
            "gate",
            "--baseline",
            str(runs_root / "baseline"),
            "--baseline-run-id",
            "baseline",
            "--candidate",
            str(runs_root / "pr_broken_loop"),
            "--db-path",
            str(db_path),
            "--gate-run-id",
            "pr_broken_loop",
            "--json",
        ],
        env=plain_env,
    )
    assert res_broken.exit_code == ExitCode.DRIFT_DETECTED, res_broken.stderr

    out_html = tmp_path / "custom_eval_dashboard.html"
    res_dash = cli.invoke(
        app,
        [
            "dashboard",
            "--db-path",
            str(db_path),
            "--html",
            str(out_html),
            "--no-open",
        ],
        env=plain_env,
    )
    assert res_dash.exit_code == ExitCode.OK, res_dash.stderr
    assert out_html.is_file()
    assert "pr_safe_prompt" in res_dash.stdout
    assert "pr_broken_loop" in res_dash.stdout
    assert "Pull Request" in res_dash.stdout
    html_text = out_html.read_text(encoding="utf-8")
    assert "pr_safe_prompt" in html_text
    assert "pr_broken_loop" in html_text


def test_docs_math_and_currency_hygiene() -> None:
    """README.md, BENCHMARK_REPORT.md, and MATH.md have no unvalidated claims or ``$-`` USD."""
    readme_text = (_REPO_ROOT / "README.md").read_text(encoding="utf-8")
    report_text = (_REPO_ROOT / "docs" / "BENCHMARK_REPORT.md").read_text(encoding="utf-8")
    math_text = (_REPO_ROOT / "docs" / "MATH.md").read_text(encoding="utf-8")

    # Private guide must not be linked from README.md or docs/MATH.md.
    assert "GETTING_STARTED.md" not in readme_text
    assert "GETTING_STARTED.md" not in math_text

    # Unvalidated calibration claims must remain absent across all public docs.
    unvalidated_tokens = (
        "keelci calibrate",
        "Dual-Anchor ONS Statistical Calibration",
        "0.0252",
        "61.59%",
    )
    for name, content in (
        ("README.md", readme_text),
        ("docs/BENCHMARK_REPORT.md", report_text),
        ("docs/MATH.md", math_text),
    ):
        for token in unvalidated_tokens:
            assert token not in content, f"Unvalidated token {token!r} found in {name}"
        assert not re.search(r"\$[+-]\d+\.\d{4}", content), f"Malformed signed USD in {name}"
        assert "$-0." not in content, f"Malformed '$-0.' USD token in {name}"
        assert "$+0." not in content, f"Malformed '$+0.' USD token in {name}"

    for name, content in (
        ("README.md", readme_text),
        ("docs/BENCHMARK_REPORT.md", report_text),
    ):
        assert not re.search(r"\$[+-]\d", content), f"Malformed signed USD in {name}"
        assert "$-" not in content, f"Malformed '$-' token in {name}"

    assert "-$0.0038" in readme_text
    assert "-$0.0038" in report_text
