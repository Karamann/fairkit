# Contributing to fairkit

Thank you for your interest in contributing to **fairkit**! Because `fairkit` is a local-first, zero-telemetry fairness auditing toolkit, we value clean, well-tested, dependency-minimal contributions.

## Development Setup

1. Fork the repository and clone your fork:

   ```bash
   git clone https://github.com/<your-username>/fairkit.git
   cd fairkit
   ```

2. Create a virtual environment and install `fairkit` with development dependencies:

   ```bash
   python -m venv .venv
   # Linux / macOS:
   source .venv/bin/activate
   # Windows (PowerShell):
   .\.venv\Scripts\Activate.ps1

   pip install -e ".[dev]"
   ```

## Code Standards & Checks

All pull requests must pass linting, formatting, and the full test suite before merging:

```bash
ruff check .
ruff format --check .
pytest -v
```

### Design Principles

- **Minimal core dependencies:** Runtime dependencies are strictly limited to `numpy` and `scikit-learn`. Do not add runtime dependencies without prior discussion in an issue.
- **Zero telemetry / offline-first:** `fairkit` must never make network calls, collect telemetry, or depend on external assets (including in exported HTML reports).
- **Type annotations & docstrings:** Add Python 3.10+ type hints and concise docstrings for all public modules, classes, and functions.
- **Test coverage:** Include unit tests in `tests/` covering both expected behavior and validation/edge cases.

## Submitting a Pull Request

1. Create a focused branch (`feat/...`, `fix/...`, or `docs/...`).
2. Make your changes and add/update tests.
3. Run `ruff check .`, `ruff format --check .`, and `pytest -v`.
4. Open a Pull Request using the PR template and describe the motivation and verification steps.
