# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `fairkit audit-embeddings` CLI subcommand supporting `.json` and `.txt`/`.vec` word embedding files, comma-separated or file-backed word lists, `--json`, `--md-out`, `--html-out`, and `--strict` CI gating.

## [0.1.0] - 2026-12-13

### Added

- Tabular classifier fairness auditing (`fairkit.tabular.audit_classifier`) with `SubgroupMetrics` and `TabularAuditResult`.
- Word Embedding Association Test (`fairkit.embeddings.audit_embeddings`) with Cohen's *d* effect size and deterministic permutation *p*-value.
- Automated `MODEL_CARD.md` and zero-dependency dark-themed `audit_report.html` dashboard generation (`fairkit.report`).
- CI/CD command-line interface (`fairkit audit`) supporting `--json`, `--md-out`, `--html-out`, and `--strict` exit gating.
- Unit test suite (`pytest`), `ruff` configuration, quickstart example, and GitHub Actions CI workflow.
