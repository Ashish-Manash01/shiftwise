# Changelog

All notable changes to this project are documented here. Format: [Keep a Changelog](https://keepachangelog.com/).

## [Unreleased]

### Added
- Phase 1: project scaffold (`pyproject.toml`, ruff, mypy, pytest, CI workflow).
- Core pydantic data models (`TestCase`, `ModelOutput`, `CaseResult`, `RunSummary`, ...).
- `shiftwise.yaml` config schema with validation and friendly errors.
- SQLite storage for runs, cases, outputs, results and fixes under `.shiftwise/`.
- Deterministic `MockProvider` with composable behaviours, a judge, a fixer and embeddings.
- `shiftwise init` and `shiftwise runs` commands.
- Test fixture that blocks all real network access.
