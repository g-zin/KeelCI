# Contributing to KeelCI

Thank you for your interest in contributing to **KeelCI**!

## Development Setup

KeelCI requires **Python 3.12+** and uses [`uv`](https://docs.astral.sh/uv/) for fast, reproducible environments.

```bash
git clone https://github.com/g-zin/KeelCI.git
cd KeelCI
uv sync --extra dev
```

*(Optional — only needed if running live Dockerized Harbor evaluations: `uv sync --extra dev --extra harbor`.)*

## Quality Gates

Before opening a pull request, make sure all four checks pass locally:

```bash
# 1. Lint & formatting checks
uv run ruff check src tests benchmarks

# 2. Strict static typing
uv run mypy src --strict

# 3. Full test suite (unit, property, integration & CLI tests)
uv run pytest -v

# 4. Monte Carlo statistical calibration check (optional for docs-only PRs)
uv run keelci calibrate --trials 10000 --tasks 50 --seed 42 --json
```

## Coding & Security Guidelines

- **Strict Typing**: All code under `src/keelci/` must pass `mypy src --strict`.
- **Zero-Harbor Core**: Core modules (`src/keelci/manifest/`, `src/keelci/core/`, `src/keelci/stats/`, `src/keelci/pruner/`, `src/keelci/cli/`) must never require `harbor` to be installed at import time. Keep Harbor integrations behind `src/keelci/protocols.py` and `src/keelci/harbor/`.
- **Offline & XSS-Safe Dashboards**: HTML/SVG reports (`html_report.py`, `suite_dashboard.py`) must remain 100% offline (zero external CDN links), escape all untrusted fields with `html.escape(..., quote=True)`, and avoid `innerHTML`, `eval`, or `document.write`.
- **No Secrets**: Never commit API keys, `.env` files, tokens, or local `.duckdb` artifacts.

## Submitting a Pull Request

1. Branch from `main` with a descriptive name (e.g. `feat/my-improvement` or `fix/edge-case`).
2. Add or update unit/integration tests covering your changes.
3. Verify `ruff`, `mypy src --strict`, and `pytest` are 100% passing.
4. Open a Pull Request describing **what** changed, **why**, and how you verified it.
