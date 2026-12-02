# Changelog

All notable changes to this project are documented here. Format: [Keep a Changelog](https://keepachangelog.com/).

## [Unreleased]

### Added
- Claude Code skill `skills/shiftwise-migrate` that drives a full migration with Shiftwise,
  plus a SkillHQ listing guide in `docs/skillhq-listing.md`.

## [0.1.1] - 2026-12-02

### Fixed
- File paths in CLI output are never hard-wrapped (long paths were split across lines,
  breaking copy-paste; caught by macOS CI).

### Changed
- Install instructions use GitHub (`pip install "git+https://github.com/Ashish-Manash01/shiftwise"`)
  until the package is on PyPI; the GitHub Action installs its own version by default.
- README: how-it-works, step-by-step guide for real apps, reading results, troubleshooting.

## [0.1.0] - 2026-12-02

### Added
- Phase 1: project scaffold (`pyproject.toml`, ruff, mypy, pytest, CI workflow).
- Core pydantic data models (`TestCase`, `ModelOutput`, `CaseResult`, `RunSummary`, ...).
- `shiftwise.yaml` config schema with validation and friendly errors.
- SQLite storage for runs, cases, outputs, results and fixes under `.shiftwise/`.
- Deterministic `MockProvider` with composable behaviours, a judge, a fixer and embeddings.
- `shiftwise init` and `shiftwise runs` commands.
- Test fixture that blocks all real network access.
- Phase 2: ingestors for native JSONL, OpenAI chat logs, CSV and prompt-template folders,
  with near-duplicate removal and seeded stratified sampling.
- Providers for OpenAI (Responses and Chat Completions), Anthropic, Google Gemini and any
  OpenAI-compatible endpoint, with tool-call translation, retries and retired-model detection.
- Pricing table with tiers, date schedules, config overrides, the Claude tokenizer factor and
  the US-inference multiplier.
- Async replay engine with concurrency, per-provider rate limits, a SQLite response cache and
  a hard budget guard.
- `shiftwise ingest`, `shiftwise estimate`, `shiftwise run` and `shiftwise cache clear`.
- Offline quickstart example in `examples/quickstart`.
- Phase 3: all comparators (exact, json_valid, json_structure, json_schema, tool_calls, regex,
  semantic, llm_judge with position swapping, length, refusal, latency, cost).
- Regression classifier with configurable severities, non-determinism handling and
  GO / GO_WITH_FIXES / NO_GO verdicts.
- Self-contained HTML report (light/dark, sortable tables, side-by-side drill-down),
  Markdown summary for PRs and full JSON results.
- `shiftwise report <run_id>`.
- Phase 4: auto-fix agent (diagnose → propose → validate on fix + holdout → select) with a
  versioned fixer prompt, an overfitting guard and fix proposals in `.shiftwise/fixes/`.
- `shiftwise run --fix`, `shiftwise fix <run_id>` and `shiftwise apply <run_id>` (diff + confirm,
  path-safe, in-place replacement).
- Phase 5: `shiftwise optimize` (quality-vs-cost ranking, Pareto chart, per-prompt routing,
  projected monthly savings) and `shiftwise scan` (bundled retirement table, optional OpenAI
  `--live` shutdown dates, floating-alias warnings, CI exit codes, JSON output).
- Phase 6: Langfuse and Helicone ingestors; PII redactor (emails, phones incl. +91, Luhn-checked
  cards, API keys, IPv4, custom regex) with stable placeholders; `--repeats` non-determinism
  detection; composite GitHub Action with PR comments and `fail-on`; example workflow;
  README, `docs/config.md`, `docs/ingest.md`.

### Fixed (found by tests during development)
- `json_structure` missed nested shape changes (DeepDiff `verbose_level=0` hides `values_changed`).
- `scan` missed single-character model suffixes like `gpt-5` when checking floating aliases.
- The redactor treated 5-part version strings as IPv4 addresses.
- Printing the Markdown report crashed on Windows consoles using the cp1252 code page.
