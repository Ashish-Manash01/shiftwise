# Shiftwise: safe LLM model migration

**Switch LLMs without breaking production: replay, compare, auto-fix, ship.**

Moving from gpt-5 to gpt-6.1, Sonnet 4.5 to 5.5, or any model to any other? This skill has Claude
Code replay your real prompts on both models with the open-source
[Shiftwise](https://github.com/Ashish-Manash01/shiftwise) CLI, then tells you exactly what breaks:
invalid JSON, schema changes, missing tool calls, quality drops, new refusals, length, latency and
cost. It proposes minimal prompt fixes, validates them on a holdout set, and gives a clear
**GO / GO_WITH_FIXES / NO_GO** verdict before you ship.

## What it does

- Scans your code for model ids and flags retired or soon-retiring models
- Builds the config and test cases from your logs (OpenAI, Langfuse, Helicone, CSV) or from your code
- Shows the cost estimate first and enforces a hard budget cap
- Runs the comparison with 12 checks and auto-fixes broken prompts
- Explains the verdict with real examples and applies fixes only with your consent
- Optionally finds cheaper models and adds a CI check for retiring models

Works with OpenAI, Anthropic, Google Gemini and any OpenAI-compatible endpoint (Azure, vLLM,
Ollama, OpenRouter). PII can be redacted before anything reaches a provider; no telemetry.

## Requirements

- Python 3.11+ (the skill installs Shiftwise from GitHub if it's missing)
- API keys, as environment variables, for the providers you compare

## Try it

After installing, ask Claude Code in a project that calls an LLM:

> Is it safe to move this app from gpt-5 to gpt-6.1?

No keys yet? Ask for the offline demo: it runs on a built-in mock model at no cost.

## Files

- `SKILL.md`: the workflow Claude follows
- `references/reading-results.md`: verdicts, severities, regression types and fixes
- `references/config.md`: `shiftwise.yaml` cheatsheet and a CI workflow

## License

Apache-2.0. Shiftwise itself is free and open source.
