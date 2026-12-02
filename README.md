# Shiftwise

[![CI](https://github.com/Ashish-Manash01/shiftwise/actions/workflows/ci.yml/badge.svg)](https://github.com/Ashish-Manash01/shiftwise/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
[![License](https://img.shields.io/badge/license-Apache--2.0-green)](LICENSE)

> **Switch LLMs safely.** Replay, compare, auto-fix, ship.

Shiftwise is an open-source, local-first CLI that turns a model migration from a guess into a
measurement. Point it at your prompts or production logs, name the old and new model, and get
back what breaks, how badly, what it costs, and **fixed prompts**, without your data leaving
your machine.

> 📸 *Screenshot / GIF placeholder:* run the offline quickstart below and capture
> `.shiftwise/reports/<run_id>/report.html` (save it as `docs/assets/report.png`).

## Contents

- [Why](#why)
- [Install](#install)
- [60-second quickstart (offline)](#60-second-quickstart-fully-offline)
- [How it works](#how-it-works)
- [Step-by-step: migrating a real app](#step-by-step-migrating-a-real-app)
- [Reading the results](#reading-the-results)
- [Features](#features) · [Providers](#supported-providers) · [Commands](#commands)
- [Configuration](#configuration) · [Privacy](#privacy) · [CI](#ci-github-action) · [Claude Code skill](#claude-code-skill)
- [Troubleshooting](#troubleshooting) · [Roadmap](#roadmap) · [Contributing](#contributing)

## Why

Providers retire models on fixed dates, cheaper models appear every month, and upgrades promise
better quality. Changing the model name is a one-line diff, but the new model can quietly change
output format, JSON shape, tool calls, tone, length, refusals, latency and cost. Nothing crashes;
things just break downstream. Shiftwise replays your real traffic on the new model, measures every
one of those differences, explains them, and proposes minimal prompt edits that fix them, validated
on a holdout set so the fix doesn't break anything else.

## Install

Shiftwise needs **Python 3.11+**. It isn't on PyPI yet, so install it from GitHub:

```bash
# Recommended: an isolated CLI install
pipx install "git+https://github.com/Ashish-Manash01/shiftwise"

# Or into the current environment
pip install "git+https://github.com/Ashish-Manash01/shiftwise"

# Optional extras: local embeddings and exact token counts
pip install "shiftwise[local,tokens] @ git+https://github.com/Ashish-Manash01/shiftwise"

shiftwise --version
```

## 60-second quickstart (fully offline)

The demo uses the built-in `MockProvider`, so it needs **no API keys and makes no network calls**.
Mock models behave like a real "new model" would: they break JSON, skip tool calls and ramble,
unless the prompt is explicit enough.

```bash
git clone https://github.com/Ashish-Manash01/shiftwise
cd shiftwise/examples/quickstart

shiftwise run --yes               # NO_GO: broken JSON, missing tool calls, rambling summaries
shiftwise run --yes --fix         # GO_WITH_FIXES: the auto-fixer repairs all three prompts
shiftwise report latest --open    # open the HTML report in your browser
shiftwise apply latest            # review the diff, accept it, and the prompt file is updated
shiftwise optimize --yes          # rank cheaper models; per-prompt routing and monthly savings
shiftwise scan .                  # flags gpt-5 (retires 2026-12-11) and claude-sonnet-4-5 (retired)
```

Everything Shiftwise writes goes to `.shiftwise/` (runs database, response cache, reports, fix
proposals). Delete that folder to start fresh.

## How it works

```
 logs / test cases ──► Ingest ──► Redact (optional) ──► Replay ──► Compare ──► Classify ──► Verdict
                       (6 formats)  (PII → <EMAIL_1>)   old + new   12 checks    severity     GO / GO_WITH_FIXES / NO_GO
                                                            │                        │
                                                            └──── Auto-fix agent ◄───┘
                                                                  diagnose → propose → validate on holdout → select
                                                                            │
                                                                            ▼
                                                               Reports: HTML · Markdown · JSON
```

1. **Ingest:** your traffic becomes normalized test cases, each tagged with a `prompt_id` (the
   feature/prompt it belongs to). If a log already contains the old model's answer, that answer
   becomes the **baseline**, so a retired model never needs to be called.
2. **Replay:** every case runs on the new model (and the old one when there's no logged answer),
   concurrently, with retries, rate limits, a response cache and a hard budget cap.
3. **Compare:** each new output is checked against the baseline: valid JSON? same JSON shape?
   schema? same tool calls? semantically similar? does a judge model rate it as good? new
   refusals? length, latency and cost changes.
4. **Classify:** failures become regression types with a severity, then a run-level verdict.
5. **Auto-fix (optional):** for each broken prompt, a fixer model proposes minimal edits; each one
   is replayed on the failing cases *and* on a held-out set of cases it never saw. Any edit that
   breaks a previously passing case is rejected.
6. **Report:** a self-contained HTML report, a Markdown summary for PRs, and full JSON.

## Step-by-step: migrating a real app

**1. Set your API keys** (environment variables only; Shiftwise never stores or logs them):

```bash
export OPENAI_API_KEY=sk-...          # PowerShell: $env:OPENAI_API_KEY = "sk-..."
export ANTHROPIC_API_KEY=sk-ant-...   # needed if the judge/fixer are Claude models
export GOOGLE_API_KEY=...             # for Gemini
```

**2. Create a config** in your project root:

```bash
shiftwise init        # asks for the current model, the candidate and the judge
```

Edit `shiftwise.yaml`. The parts that matter most:

```yaml
models:
  from: openai/gpt-5                    # what you run today
  to: openai/gpt-6.1-sol                # what you want to switch to
  judge: anthropic/claude-sonnet-5-5    # scores quality; pick a different family than `to`
  fixer: anthropic/claude-opus-5-5      # writes prompt fixes; use your strongest model
  embedding: openai/text-embedding-3-small
budget:
  max_budget_usd: 10                    # hard cap; the run aborts if it's exceeded
prompts:
  extract_invoice:                      # per-feature rules (keys are prompt_ids)
    tags: [critical]                    # broken JSON here = critical
    comparators: [json_valid, json_structure, json_schema]
    expected_schema: ./schemas/invoice.json
    source: ./prompts/extract_invoice.txt   # lets `shiftwise apply` update this file
```

**3. Bring your data.** Use whichever you have:

| You have... | Do this |
|---|---|
| OpenAI-format request/response logs | `shiftwise ingest logs.jsonl --format openai_chat --sample 300 --redact -o cases.jsonl` |
| Langfuse or Helicone exports | `shiftwise ingest export.json --format langfuse` (or `helicone`) |
| A spreadsheet of examples | CSV with columns `prompt_id, system, user, expected_output` |
| Only prompt templates | A folder of `name.txt` templates with `{{variables}}` + `cases.yaml` |

Set `data.source: ./cases.jsonl` in the config. Details: [docs/ingest.md](docs/ingest.md).
Aim for **20–50 cases per prompt** covering real variety; `--sample` keeps every prompt represented.

**4. Check the cost before spending anything:**

```bash
shiftwise estimate
```

**5. Run the comparison:**

```bash
shiftwise run                 # asks for confirmation if the estimate exceeds your budget
shiftwise run --repeats 3     # optional: run each case 3x to separate real regressions from noise
```

**6. Let Shiftwise fix what broke, then review:**

```bash
shiftwise fix latest          # or add --fix to `run`
shiftwise report latest --open
shiftwise apply latest        # shows each diff and asks before touching any file
```

**7. (Optional) Find a cheaper model, and catch future retirements:**

```bash
shiftwise optimize --candidates openai/gpt-6.1-terra,openai/gpt-6-luna,google/gemini-3.5-flash-lite
shiftwise scan .              # add to CI to fail builds that use retiring models
```

**8. Gate future changes in CI** with the [GitHub Action](#ci-github-action).

## Reading the results

**Verdict**

| Verdict | Meaning | What to do |
|---|---|---|
| ✅ `GO` | No high/critical regressions and pass rate ≥ `go_threshold` (95%) | Ship it |
| 🟡 `GO_WITH_FIXES` | Remaining issues are medium/low, or every serious one was fixed by the auto-fixer | Apply the fixes (`shiftwise apply`), then ship |
| 🔴 `NO_GO` | Unresolved high/critical regressions | Read the report; adjust prompts, try another model, or keep the old one |

**Severity:** **critical**: errors, broken JSON/schema on `critical` prompts, missing tool calls.
**High**: schema violations, changed tool calls, new refusals, judge score < 0.4.
**Medium**: quality drops. **Low**: length/latency drift and flaky-but-mostly-passing cases.
A case *passes* at `none` or `low`. You can override any of these under `verdict.severity_overrides`.

**The HTML report** has the verdict and cost/latency deltas at the top, breakdowns by severity
and regression type, a sortable per-prompt table, side-by-side old vs new outputs with every
comparator's details, prompt diffs from the auto-fixer, and (for `optimize`) a quality-vs-cost chart.

**Exit codes** (for scripts and CI): `0` GO / GO_WITH_FIXES · `1` NO_GO or threshold breached ·
`2` usage/config error · `3` budget exceeded or declined.

## Features

- **Ingest** native JSONL, OpenAI chat logs, CSV, Langfuse, Helicone, or `{{variable}}` prompt
  templates; near-duplicate removal; seeded stratified `--sample N`.
- **Replay** asynchronously with concurrency, per-provider rate limits, retries with backoff, a
  SQLite response cache (re-runs are free), a cost estimate up front, and a hard budget cap.
- **Compare** with 12 comparators: `exact`, `json_valid`, `json_structure`, `json_schema`,
  `tool_calls`, `regex`, `semantic`, `llm_judge` (pairwise, position-swapped), `length`,
  `refusal`, `latency`, `cost`.
- **Classify** into `FORMAT_BROKEN`, `SCHEMA_VIOLATION`, `TOOL_CALL_MISSING`, `TOOL_CALL_CHANGED`,
  `QUALITY_DROP`, `NEW_REFUSAL`, `LENGTH_DRIFT`, `LATENCY_REGRESSION`, `ERROR`, `NONDETERMINISTIC`.
- **Auto-fix** with a holdout guard against overfitting; fixes are written to
  `.shiftwise/fixes/<prompt_id>.md` and applied only with your confirmation.
- **Optimize:** quality-vs-cost ranking, Pareto frontier, per-prompt routing, monthly savings.
- **Scan:** retiring models and floating aliases in your code, with CI exit codes.
- **Provider quirks handled:** Anthropic's removed sampling params and ~30% larger tokenizer
  (4.7+), OpenAI Responses vs Chat APIs and long-context tiers, Gemini silent re-routing and
  date-based pricing, retired-model fallbacks to logged baselines.

### Supported providers

| Provider | Model string | Notes |
|---|---|---|
| OpenAI | `openai/gpt-6.1-sol` | Responses API (default for `gpt-6*`) or Chat Completions (`api: chat`) |
| Anthropic | `anthropic/claude-sonnet-5-5` | Drops removed sampling params on API `2026-10-21`+; US-inference multiplier |
| Google Gemini | `google/gemini-4-neon` | Flags silent re-routing of deprecated models |
| OpenAI-compatible | `ollama/llama3`, `vllm/...`, `openrouter/...`, or any `providers:` entry with `base_url` | Azure, vLLM, Ollama, OpenRouter... |
| Mock | `mock/gold`, `mock/gold+break_json` | Deterministic and offline; for tests and demos |
| Local embeddings | `local/all-MiniLM-L6-v2` | Needs the `local` extra |

Prices live in [`shiftwise/data/pricing.yaml`](shiftwise/data/pricing.yaml) (tiers, date
schedules, `source_url` and `last_verified`); override any entry under `pricing:` in your config.
Unknown models are reported as "cost unknown", never guessed.

## Commands

```
shiftwise init                         create shiftwise.yaml + example cases
shiftwise ingest <source>              normalize logs into cases.jsonl (--format, --sample, --redact)
shiftwise estimate --from A --to B     cost estimate, no API calls
shiftwise run --from A --to B          replay, compare, classify, report (--fix, --repeats, --redact, --sample)
shiftwise fix <run_id>                 run the auto-fixer on an existing run
shiftwise apply <run_id>               review and apply proposed prompt fixes
shiftwise optimize --candidates B,C    rank models by quality vs cost
shiftwise scan [path]                  find retiring models and floating aliases in code
shiftwise report <run_id>              regenerate html | md | json (--open)
shiftwise runs                         list previous runs
shiftwise cache clear                  delete cached responses
```

Every command accepts `--config` and `--verbose` and has `--help`. Run ids accept `latest` or any
unique prefix.

## Configuration

`shiftwise init` writes a starter file. The full reference is [docs/config.md](docs/config.md),
and [examples/shiftwise.yaml](examples/shiftwise.yaml) is a complete example. CLI flags override
config values for a single run.

## Privacy

- **Local-first.** Runs, cache and reports live in `.shiftwise/` (git-ignored automatically).
  Nothing is sent anywhere except the model providers you configure.
- **Redaction.** `--redact` (or `privacy.redact: true`) replaces emails, phone numbers (including
  Indian `+91` formats), Luhn-valid card numbers, API keys, IPv4 addresses and your own regexes
  with stable placeholders like `<EMAIL_1>` *before* anything reaches a provider. Only counts are
  printed, never values.
- **No telemetry.** Shiftwise collects nothing, ever.
- API keys are read from environment variables only and never logged. Prompts are logged only at
  DEBUG level. No code from ingested data is ever executed.

## CI: GitHub Action

```yaml
# .github/workflows/shiftwise.yml
permissions: { contents: read, pull-requests: write }
jobs:
  migration-check:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: Ashish-Manash01/shiftwise@v0.1.1
        with:
          config: shiftwise.yaml
          fail-on: no_go        # or high | critical
          budget: "5"
        env:
          OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
```

The action installs Shiftwise, runs it, uploads the HTML report as an artifact, posts (or updates)
the Markdown summary as a PR comment, and fails the job according to `fail-on`. Add your API keys
under *Settings → Secrets and variables → Actions*. See
[examples/github-workflow.yml](examples/github-workflow.yml) for a complete workflow, including a
`shiftwise scan` job.

## Claude Code skill

[`skills/shiftwise-migrate`](skills/shiftwise-migrate/SKILL.md) teaches Claude Code to run a
whole migration for you: scan for model ids, build the config and test cases, estimate cost, run
with auto-fix, explain the verdict and apply fixes with your consent.

**Install from [SkillHQ](https://skillhq.dev/skills/manash)** (paid listing, supports the project):

```bash
skillhq install manash/shiftwise-migrate
```

**Or install from this repo** (free): copy the folder into `~/.claude/skills/` (all projects) or
`.claude/skills/` (one project).

```bash
git clone https://github.com/Ashish-Manash01/shiftwise
cp -r shiftwise/skills/shiftwise-migrate ~/.claude/skills/
```

Then ask Claude Code, in a project that calls an LLM: *"Is it safe to move this app from gpt-5 to
gpt-6.1?"* With no API keys, ask for the offline demo instead.

Maintainers: publishing and updating the SkillHQ listing is covered in
[docs/skillhq-listing.md](docs/skillhq-listing.md).

## Troubleshooting

| Problem | Fix |
|---|---|
| `OPENAI_API_KEY not set` | Export the key in the same shell, or set `api_key_env` for the provider in `shiftwise.yaml`. |
| `cost unknown` for a model | It isn't in the bundled price table: add it under `pricing:` in your config. |
| `semantic comparator skipped` | Set `models.embedding` (Anthropic has no embeddings API; use an OpenAI/Google model or `local/...`). |
| `llm_judge skipped` | Set `models.judge`. A warning also appears if the judge is the same model as the candidate. |
| Baseline errors / "model is probably retired" | Use logs that contain the old model's answers; they become the baseline automatically. |
| Run aborted with exit code 3 | The budget cap was hit. Raise `budget.max_budget_usd` or use `--sample`. |
| Results look noisy | Use `--repeats 3`. Cases that only fail sometimes are marked `NONDETERMINISTIC` (low severity). |
| `shiftwise apply` says the source file is unknown | Set `prompts.<id>.source` to the file containing that prompt, or copy it from `.shiftwise/fixes/`. |
| Re-runs return identical results | That's the response cache. Use `--no-cache` or `shiftwise cache clear`. |

## Roadmap

- Publish to PyPI (`pip install shiftwise`)
- Hosted dashboards, scheduled re-checks and retirement alerts (email/Slack)
- Shadow mode: continuously compare a sample of live traffic against a candidate model
- A routing proxy driven by `optimize` recommendations
- Multimodal and multi-turn agent-trajectory comparison
- A VS Code extension with inline deprecation warnings
- Batch-API pricing

## Contributing

```bash
git clone https://github.com/Ashish-Manash01/shiftwise && cd shiftwise
python -m venv .venv && . .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest --cov=shiftwise        # tests never touch the network (a fixture blocks it)
ruff check . && ruff format --check . && mypy shiftwise
```

Read [DECISIONS.md](DECISIONS.md) for design choices and keep [CHANGELOG.md](CHANGELOG.md) up to
date. New providers implement `shiftwise.providers.base.Provider`; new comparators subclass
`shiftwise.compare.base.Comparator` and register in `compare/base.py`. Pricing and retirement data
must cite an official `source_url`. Never call real LLM APIs in tests: use `MockProvider`.

## License

[Apache-2.0](LICENSE)
