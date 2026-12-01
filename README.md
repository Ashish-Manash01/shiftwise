# Shiftwise

> **Switch LLMs safely.** Replay, compare, auto-fix, ship.

Shiftwise is an open-source, local-first CLI that turns a model migration from a guess into a
measurement. Point it at your prompts or production logs, name the old and new model, and get
back what breaks, how badly, what it costs, and **fixed prompts**, without your data leaving
your machine.

> 📸 *Screenshot / GIF placeholder:* run the offline quickstart below and capture
> `.shiftwise/reports/<run_id>/report.html` (save it as `docs/assets/report.png`).

## Why

Providers retire models on fixed dates, cheaper models appear every month, and upgrades promise
better quality. Changing the model name is a one-line diff, but the new model can quietly change
output format, JSON shape, tool calls, tone, length, refusals, latency and cost. Nothing crashes;
things just break downstream. Shiftwise replays your real traffic on the new model, measures every
one of those differences, explains them, and proposes minimal prompt edits that fix them, validated
on a holdout set so the fix doesn't break anything else.

## 60-second quickstart (fully offline)

The demo uses the built-in `MockProvider`, so it needs no API keys and makes no network calls.

```bash
pipx install shiftwise            # or: pip install shiftwise
git clone https://github.com/your-org/shiftwise && cd shiftwise/examples/quickstart

shiftwise run --yes               # NO_GO: broken JSON, missing tool calls, rambling summaries
shiftwise run --yes --fix         # GO_WITH_FIXES: the auto-fixer repairs all three prompts
shiftwise report latest --open    # open the HTML report
shiftwise apply latest            # review the diff, accept it, and the prompt file is updated
shiftwise optimize --yes          # rank cheaper models; per-prompt routing and monthly savings
shiftwise scan .                  # flags gpt-5 (retires 2026-12-11) and claude-sonnet-4-5 (retired)
```

## Real-world quickstart

```bash
export OPENAI_API_KEY=...          # and/or ANTHROPIC_API_KEY, GOOGLE_API_KEY
shiftwise init                     # writes shiftwise.yaml + example cases.jsonl
shiftwise ingest logs/prod.jsonl --sample 300 --redact -o cases.jsonl
shiftwise estimate --from openai/gpt-5 --to openai/gpt-6.1-sol   # cost before spending a cent
shiftwise run --from openai/gpt-5 --to openai/gpt-6.1-sol --fix
```

If the old model is already retired, logged responses become the baseline automatically, so you
don't need to call it.

## Features

- **Ingest** real traffic or test cases: native JSONL, OpenAI chat logs, CSV, Langfuse exports,
  Helicone exports, or a folder of `{{variable}}` prompt templates. Near-duplicates are removed and
  `--sample N` is stratified so every prompt is represented. See [docs/ingest.md](docs/ingest.md).
- **Replay** asynchronously with concurrency, per-provider rate limits, retries with backoff, a
  SQLite response cache (re-runs are free), a cost estimate before spending, and a hard budget cap.
- **Compare** with 12 comparators: `exact`, `json_valid`, `json_structure`, `json_schema`,
  `tool_calls`, `regex`, `semantic` (embeddings), `llm_judge` (pairwise, position-swapped),
  `length`, `refusal`, `latency` and `cost`.
- **Classify** regressions (`FORMAT_BROKEN`, `SCHEMA_VIOLATION`, `TOOL_CALL_MISSING`,
  `TOOL_CALL_CHANGED`, `QUALITY_DROP`, `NEW_REFUSAL`, `LENGTH_DRIFT`, `LATENCY_REGRESSION`,
  `ERROR`, `NONDETERMINISTIC`) with severities and a **GO / GO_WITH_FIXES / NO_GO** verdict.
  `--repeats K` separates real regressions from noise.
- **Auto-fix**: an agent loop diagnoses failures, proposes minimal prompt edits, validates each on
  the failing cases *and* a seeded holdout of passing cases, and keeps the best. Fixes go to
  `.shiftwise/fixes/`. Nothing is ever applied without your confirmation (`shiftwise apply`).
- **Report**: a single self-contained HTML file (no CDN, light/dark, sortable tables, side-by-side
  outputs, prompt diffs, Pareto chart), a Markdown summary for PRs and Slack, and full JSON.
- **Optimize**: rank candidate models by quality vs cost, chart the Pareto frontier, and get
  per-prompt routing recommendations with projected monthly savings.
- **Scan**: find model ids in your code and flag upcoming retirements and floating aliases;
  exits non-zero for CI.

### Supported providers

| Provider | Model string | Notes |
|---|---|---|
| OpenAI | `openai/gpt-6.1-sol` | Responses API (default for `gpt-6*`) or Chat Completions (`api: chat`) |
| Anthropic | `anthropic/claude-sonnet-5-5` | Drops removed sampling params on API `2026-10-21`+; US-inference pricing multiplier |
| Google Gemini | `google/gemini-4-neon` | Flags silent re-routing of deprecated models |
| OpenAI-compatible | `ollama/llama3`, `vllm/...`, `openrouter/...`, or any `providers:` entry with `base_url` | Azure, vLLM, Ollama, OpenRouter... |
| Mock | `mock/gold`, `mock/gold+break_json` | Deterministic, offline; used by tests and the demo |
| Local embeddings | `local/all-MiniLM-L6-v2` | `pip install 'shiftwise[local]'` |

Prices live in [`shiftwise/data/pricing.yaml`](shiftwise/data/pricing.yaml) (tiers, date-based
schedules, `source_url`/`last_verified`), and you can override any entry under `pricing:`.
Unknown models are reported as "cost unknown", never guessed.

## Configuration

Everything lives in `shiftwise.yaml`; `shiftwise init` writes a starter file. The full reference
is in [docs/config.md](docs/config.md), and [examples/shiftwise.yaml](examples/shiftwise.yaml) is a
complete example.

```yaml
models:
  from: openai/gpt-5
  to: openai/gpt-6.1-sol
  judge: anthropic/claude-sonnet-5-5
  fixer: anthropic/claude-opus-5-5
  embedding: openai/text-embedding-3-small
data: {source: ./logs/prod_sample.jsonl, format: openai_chat, sample: 300}
budget: {max_budget_usd: 10}
prompts:
  extract_invoice: {tags: [critical], comparators: [json_schema, tool_calls], expected_schema: ./schemas/invoice.json}
```

## Commands

```
shiftwise init                         create shiftwise.yaml + example cases
shiftwise ingest <source>              normalize logs into cases.jsonl (--format, --sample, --redact)
shiftwise estimate --from A --to B     cost estimate, no API calls
shiftwise run --from A --to B          replay, compare, classify, report (--fix, --repeats, --redact)
shiftwise fix <run_id>                 run the auto-fixer on an existing run
shiftwise apply <run_id>               review and apply proposed prompt fixes
shiftwise optimize --candidates B,C    rank models by quality vs cost
shiftwise scan [path]                  find retiring models and floating aliases in code
shiftwise report <run_id>              regenerate html | md | json (--open)
shiftwise runs                         list previous runs
shiftwise cache clear                  delete cached responses
```

Every command accepts `--config` and `--verbose`. Exit codes: `0` ok/GO, `1` NO_GO or threshold
breached, `2` usage/config error, `3` budget exceeded. Run ids accept `latest` or a unique prefix.

## Privacy

- **Local-first.** Runs, cache and reports live in `.shiftwise/` in your project (git-ignored
  automatically). Nothing is sent anywhere except the model providers you configure.
- **Redaction.** `--redact` (or `privacy.redact: true`) replaces emails, phone numbers (including
  Indian `+91` formats), card numbers (Luhn-checked), API keys, IPv4 addresses and your own regexes
  with stable placeholders like `<EMAIL_1>` *before* anything reaches a provider. Only counts are
  printed, never values.
- **No telemetry.** Shiftwise collects nothing, ever.
- API keys are read from environment variables only and are never logged. Prompts are logged only
  at DEBUG level. No code from ingested data is ever executed.

## CI: GitHub Action

```yaml
- uses: your-org/shiftwise@v0.1.0
  with:
    config: shiftwise.yaml
    fail-on: no_go        # or high | critical
    budget: "5"
  env:
    OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
```

The action runs `shiftwise run`, uploads the HTML report as an artifact, posts (or updates) the
Markdown summary as a PR comment, and fails the job according to `fail-on`. See
[examples/github-workflow.yml](examples/github-workflow.yml) for a complete workflow, including a
`shiftwise scan` job that fails when your code references retiring models.

## Roadmap

- Hosted dashboards, scheduled re-checks and retirement alerts (email/Slack)
- Shadow mode: continuously compare a sample of live traffic against a candidate model
- A routing proxy driven by `optimize` recommendations
- Multimodal and multi-turn agent-trajectory comparison
- A VS Code extension with inline deprecation warnings
- Batch-API pricing

## Contributing

```bash
git clone https://github.com/your-org/shiftwise && cd shiftwise
python -m venv .venv && . .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest --cov=shiftwise        # tests never touch the network (a fixture blocks it)
ruff check . && ruff format --check . && mypy shiftwise
```

Please read [DECISIONS.md](DECISIONS.md) for design choices and keep [CHANGELOG.md](CHANGELOG.md)
up to date. New providers implement `shiftwise.providers.base.Provider`; new comparators subclass
`shiftwise.compare.base.Comparator` and register in `compare/base.py`. Pricing and retirement data
must cite an official `source_url`.

## License

[Apache-2.0](LICENSE)
