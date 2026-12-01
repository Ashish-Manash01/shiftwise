# Build Prompt for Claude Code: **Shiftwise**

> *Switch LLMs safely. Replay, compare, auto-fix, ship.*

Copy everything below the line into Claude Code (or save this file in an empty repo and tell Claude Code: "Read SHIFTWISE_BUILD_PROMPT.md and build it phase by phase").

---

## 0. Instructions to Claude Code (read first)

You are building **Shiftwise**, an open-source, local-first CLI tool and agent that helps engineering teams **migrate their LLM-powered applications from one model to another safely**, whether the reason is a forced model retirement, cost savings, or an upgrade.

How to work:
1. **Build in the phases listed in Section 12, in order.** Finish, test and commit each phase before starting the next. At the end of each phase, print a short summary of what was built, what was tested and what is next.
2. **Never call real LLM APIs in tests.** Use the `MockProvider` (Section 6.1) and recorded fixtures.
3. **Ask me before** adding any dependency not listed in Section 4, changing the config schema after Phase 2, or making architectural changes that contradict this document.
4. Prefer **simple, readable code** over clever abstractions. Type hints everywhere. Docstrings on public functions.
5. If something in this spec is ambiguous, pick the simplest reasonable option, note it in `DECISIONS.md`, and continue.
6. Keep a running `CHANGELOG.md`.

---

## 1. Problem statement

Teams shipping AI features constantly have to change the model underneath them:
- **Forced migrations:** providers retire models on fixed dates, and requests to retired models fail outright.
- **Cost optimisation:** a cheaper model might handle most prompts just as well.
- **Upgrades:** a newer model is released and the team wants to know if it is better *for their app*.

Changing the model name is one line of code, but the new model can silently change **output format, JSON shape, tool-calling behaviour, tone, length, refusals, latency and cost**. Nothing crashes, and things just quietly break downstream. Today teams handle this with ad-hoc scripts, internal playbooks and "vibes".

**Shiftwise turns a model migration from a guess into a measurement, and then helps fix what broke.**

---

## 2. Product goals

### Core user promise
> "Point Shiftwise at your prompts and logs, tell it the old and new model, and get back: what breaks, how badly, how much it costs, and fixed prompts, in minutes, without your data leaving your machine."

### Goals (v1)
- G1. Ingest real LLM traffic or test cases from common formats.
- G2. Replay that traffic against one or more candidate models.
- G3. Compare old and new outputs with multiple comparators (structural, semantic, LLM-judge, cost, latency).
- G4. Classify regressions by type and severity.
- G5. **Auto-fix**: an agent loop that rewrites prompts to fix regressions, validated against a holdout set.
- G6. Produce a clear migration report (HTML, Markdown, JSON) with a go/no-go verdict.
- G7. **Cost-savings mode**: rank candidate models by quality vs cost.
- G8. A GitHub Action that runs Shiftwise in CI and comments results on PRs.
- G9. A deprecation watcher that warns about upcoming model retirements used in the codebase.

### Non-goals (v1)
- No hosted SaaS, user accounts or billing (design so it can be added later).
- No fine-tuning.
- No web dashboard beyond the static HTML report.
- No telemetry of any kind.

---

## 3. Target users and user stories

**Primary user:** an AI/ML or backend engineer at a startup or mid-size company with 1–50 LLM-powered features.

User stories:
1. *As an engineer*, I get an email saying my model retires in 60 days. I run `shiftwise run --from <old> --to <new>` and within 15 minutes I know which prompts break.
2. *As an engineer*, I want Shiftwise to **propose fixed prompts** for the broken cases, and show me before/after diffs I can accept.
3. *As an engineering lead*, I want a one-page report with a **go/no-go verdict** to share with my team.
4. *As a cost-conscious founder*, I run `shiftwise optimize --candidates a,b,c` and see "Model B keeps 97% quality at 40% of the cost".
5. *As a team*, we want CI to block a PR that changes the model name if the regression score drops below a threshold.
6. *As a security-conscious company*, I need everything to run locally, with optional PII redaction before anything is sent to any provider.

---

## 4. Tech stack

| Concern | Choice |
|---|---|
| Language | Python 3.11+ |
| CLI | `typer` + `rich` (pretty terminal output, progress bars) |
| Config | YAML via `pyyaml`, validated with `pydantic` v2 |
| LLM providers | Official SDKs: `openai`, `anthropic`, `google-genai`, behind our own `Provider` interface. Also support any **OpenAI-compatible endpoint** (Ollama, vLLM, Azure, OpenRouter) through `base_url`. Do **not** use third-party multi-provider wrapper libraries. |
| Async / concurrency | `asyncio` + `httpx`, with a per-provider rate limiter (token bucket) |
| JSON diffing | `deepdiff` |
| JSON schema | `jsonschema` |
| Embeddings (semantic similarity) | Provider embedding APIs through the same Provider interface; optional local fallback via `sentence-transformers` as an **optional extra** |
| Storage / cache | SQLite (stdlib `sqlite3`) for runs, results and a response cache |
| Reports | `jinja2` templates producing a single self-contained HTML file, plus Markdown and JSON |
| Testing | `pytest`, `pytest-asyncio`, `pytest-cov` |
| Lint / format | `ruff` (lint + format), `mypy` (strict on `shiftwise/core`) |
| Packaging | `pyproject.toml` (hatchling), installable via `pip install shiftwise` / `pipx` |
| CI | GitHub Actions |

---

## 5. Architecture

```
            ┌──────────────┐
 logs/tests │  Ingestors   │  JSONL, CSV, OpenAI-format, Langfuse export, Helicone export
 ─────────▶ │              │
            └──────┬───────┘
                   ▼  normalized TestCase objects
            ┌──────────────┐
            │  Redactor    │  optional PII scrubbing (emails, phones, keys, custom regex)
            └──────┬───────┘
                   ▼
            ┌──────────────┐      ┌──────────────┐
            │ Replay Engine│◀────▶│  Providers   │  OpenAI, Anthropic, Google, OpenAI-compatible, Mock
            │ (async, cache│      └──────────────┘
            │  rate-limit) │
            └──────┬───────┘
                   ▼  baseline vs candidate outputs
            ┌──────────────┐
            │ Comparators  │  exact, json-structure, schema, tool-calls, semantic, llm-judge,
            │              │  length, refusal, latency, cost
            └──────┬───────┘
                   ▼
            ┌──────────────┐
            │ Classifier   │  regression type + severity + overall verdict
            └──────┬───────┘
                   ▼
     ┌─────────────┴─────────────┐
     ▼                           ▼
┌──────────────┐          ┌──────────────┐
│ Auto-Fix     │          │  Reporter    │  HTML / MD / JSON, PR comment
│ Agent loop   │─────────▶│              │
└──────────────┘          └──────────────┘
```

### 5.1 Core data models (pydantic)

```python
class Message(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str | list[dict]  # allow multimodal parts, but v1 only handles text
    name: str | None = None
    tool_call_id: str | None = None


class ToolSpec(BaseModel):
    name: str
    description: str | None
    parameters: dict  # JSON schema


class TestCase(BaseModel):
    id: str  # stable hash of prompt_id + inputs
    prompt_id: str  # groups cases that share a prompt template
    messages: list[Message]
    tools: list[ToolSpec] = []
    params: dict = {}  # temperature, max_tokens, response_format, etc.
    expected_output: str | None = None  # optional golden answer
    expected_schema: dict | None = None
    baseline_output: ModelOutput | None = None  # from logs, if already recorded
    tags: list[str] = []
    metadata: dict = {}


class ModelOutput(BaseModel):
    text: str | None
    tool_calls: list[dict] = []
    finish_reason: str | None
    input_tokens: int | None
    output_tokens: int | None
    latency_ms: float | None
    cost_usd: float | None
    raw: dict | None = None
    error: str | None = None


class ComparisonResult(BaseModel):
    comparator: str
    score: float  # 0.0 (totally different/bad) .. 1.0 (equivalent/good)
    passed: bool
    details: dict


class CaseResult(BaseModel):
    case_id: str
    prompt_id: str
    baseline: ModelOutput
    candidate: ModelOutput
    comparisons: list[ComparisonResult]
    regression_types: list[str]
    severity: Literal["none", "low", "medium", "high", "critical"]


class RunSummary(BaseModel):
    run_id: str
    from_model: str
    to_model: str
    total_cases: int
    pass_rate: float
    by_severity: dict[str, int]
    by_regression_type: dict[str, int]
    by_prompt: dict[str, dict]
    cost_baseline_usd: float
    cost_candidate_usd: float
    latency_p50_ms: dict[str, float]
    latency_p95_ms: dict[str, float]
    verdict: Literal["GO", "GO_WITH_FIXES", "NO_GO"]
```

---

## 6. Feature specifications

### 6.1 Providers
- An abstract `Provider` with `async complete(case, model, params) -> ModelOutput` and `async embed(texts, model) -> list[list[float]]`.
- Implementations: `OpenAIProvider`, `AnthropicProvider`, `GoogleProvider`, `OpenAICompatibleProvider` (custom `base_url`), and `MockProvider`.
- **Model string format:** `provider/model-name`, e.g. `openai/gpt-4o`, `anthropic/<model>`, `ollama/llama3`.
- Translate our normalized `TestCase` (messages + tools) into each provider's native format, including tool/function calling, and back.
- API keys come from environment variables only (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`, or a custom `api_key_env` per provider in config). **Never log keys.**
- **Pricing table:** `shiftwise/data/pricing.yaml`. Seed it with the data in **Appendix A** exactly. The schema must support: input / cached input / output price per 1M tokens, **prompt-size tiers** (e.g. a different price above 100K or 272K input tokens), **effective dates** (introductory prices that change on a date), a `source_url` and a `last_verified` date. Users can override any entry in config. Unknown models: warn and report cost as "unknown"; never guess.
- Respect the provider quirks in **Appendix C** (removed sampling params, tokenizer differences, long-context tiers).
- Retries with exponential backoff on 429/5xx; configurable timeout.
- `MockProvider`: deterministic, configurable behaviours (echo, return fixture, inject JSON breakage, drop tool calls, change length) to test every comparator and the fix loop.

### 6.2 Ingestors
Each one turns a source into `list[TestCase]`:
- `jsonl`: one object per line in our native TestCase format (document it).
- `openai_chat`: logs in OpenAI chat-completions request/response format.
- `csv`: columns `prompt_id, system, user, expected_output` (simple onboarding path).
- `langfuse`: Langfuse trace/generation export JSON.
- `helicone`: Helicone request export.
- `prompts_dir`: a folder of prompt templates (`.txt`/`.md` with `{{variables}}`) + a `cases.yaml` of variable values. This serves teams with no logs.

Other ingestion requirements:
- Deduplicate near-identical cases.
- `--sample N` with **stratified sampling by prompt_id** so every prompt is represented.
- If a log already contains the old model's response, use it as the **baseline** (no need to re-call the old model, which may already be retired).

### 6.3 Redactor (privacy)
- Off by default, enabled with `redact: true` or `--redact`.
- Built-in patterns: emails, phone numbers (including Indian +91 formats), credit-card-like numbers, API-key-like strings, IPv4 addresses.
- Custom regex list in config.
- Replace values with stable placeholders (`<EMAIL_1>`) so comparisons still work.
- Print a redaction summary (counts per type), never the values.

### 6.4 Replay engine
- Runs baseline (if not from logs) and candidate model(s) for every case.
- Async with configurable `concurrency` (default 8) and per-provider rate limits.
- **SQLite response cache** keyed by hash(model, messages, tools, params). Re-runs are free and instant. `--no-cache` to bypass.
- **Dry-run / cost estimate:** `shiftwise estimate` counts tokens (approximate, ~4 chars/token, or tiktoken if installed as an optional extra) and prints the estimated cost **before** spending money. `run` asks for confirmation if the estimate exceeds `max_budget_usd` (config), unless `--yes`.
- Hard budget guard: abort if actual spend exceeds `max_budget_usd`.
- `--repeats K` to run each case K times and measure **non-determinism** (variance), since some "regressions" are just noise.
- Progress bar with live pass/fail counts.

### 6.5 Comparators
Each one returns `ComparisonResult`. They are enabled and configured per prompt or globally:

| Comparator | What it checks |
|---|---|
| `exact` | Byte-for-byte equality (useful for classification/deterministic prompts) |
| `json_valid` | Candidate output parses as JSON when the baseline did |
| `json_structure` | Same keys, types and nesting as the baseline (`deepdiff`); reports added/removed/changed paths |
| `json_schema` | Output validates against `expected_schema` |
| `tool_calls` | Same tools called, same order (configurable), arguments structurally equivalent |
| `regex` | User-defined must-match / must-not-match patterns |
| `semantic` | Embedding cosine similarity ≥ threshold (default 0.85) |
| `llm_judge` | A judge model rates whether the candidate is **as good or better** than the baseline for the task, using a rubric; returns a score + reasoning. The judge model is configurable and must differ from the candidate by default (warn if the same). Use pairwise comparison with **position swapping** to reduce bias. |
| `length` | Output length ratio within bounds (default 0.5x–2x) |
| `refusal` | Detects new refusals/"I can't help with that" where the baseline answered |
| `latency` | p50/p95 comparison |
| `cost` | Per-case and total cost delta |

### 6.6 Regression classifier
Map comparator failures to regression types:
`FORMAT_BROKEN`, `SCHEMA_VIOLATION`, `TOOL_CALL_CHANGED`, `TOOL_CALL_MISSING`, `QUALITY_DROP`, `NEW_REFUSAL`, `LENGTH_DRIFT`, `LATENCY_REGRESSION`, `ERROR`, `NONDETERMINISTIC` (fails sometimes across repeats).

Severity rules (configurable):
- **critical:** errors, broken JSON or schema violations on prompts tagged `critical`, missing tool calls.
- **high:** schema violations, tool-call changes, new refusals, judge score < 0.4.
- **medium:** quality drop (judge 0.4–0.7), semantic below threshold.
- **low:** length/latency drift only.

Verdict:
- `GO`: no critical/high regressions and pass rate ≥ `go_threshold` (default 0.95).
- `GO_WITH_FIXES`: only issues that the auto-fixer resolved, or medium/low ones.
- `NO_GO`: anything else.

### 6.7 Auto-fix agent (the core differentiator)
For each `prompt_id` with regressions:
1. **Diagnose:** send the fixer model the prompt, failing examples (baseline vs candidate outputs + comparator details) and passing examples. Ask for a diagnosis of *why* the new model behaves differently.
2. **Propose:** generate up to N (default 3) prompt revisions, each a minimal, targeted edit with a rationale (e.g. "added explicit JSON-only instruction", "moved schema to the end", "added an example").
3. **Validate:** re-run each revision on the new model against (a) the **failing cases** and (b) a **holdout set of previously passing cases** to make sure nothing else breaks. This prevents overfitting.
4. **Select:** pick the revision with the best combined score. Stop when all pass, or after `max_iterations` (default 3), or when the budget runs out.
5. **Output:** a unified diff of old vs new prompt, before/after metrics, and the rationale. **Never silently overwrite user files.** Write fixes to `.shiftwise/fixes/<prompt_id>.md` and optionally apply them via `shiftwise apply <run_id>` with interactive confirmation.
6. Also suggest **parameter changes** when relevant (e.g. temperature, `response_format`/structured output mode, max_tokens).
7. Split cases into a fix set and a holdout set with a fixed random seed for reproducibility.

The fixer system prompt lives in `shiftwise/agents/prompts/fixer.md` and is versioned. It instructs the model to make **minimal edits**, preserve intent and variables (`{{var}}`), and never remove safety instructions.

### 6.8 Cost-savings mode: `shiftwise optimize`
- Input: a baseline model + a list of candidate models.
- Runs every candidate, computes quality score (aggregate pass rate + mean judge score) and total cost.
- Outputs a ranked table and a **quality vs cost chart** (Pareto frontier) in the HTML report.
- Per-prompt recommendation: "Prompt `summarize_ticket` is safe on the cheaper model; keep `extract_invoice` on the stronger one." This enables **model routing** recommendations.
- Shows projected monthly savings if the user provides `monthly_calls` per prompt in config.

### 6.9 Deprecation watcher: `shiftwise scan`
- Statically scans a codebase (`.py`, `.ts`, `.js`, `.go`, `.yaml`, `.json`, `.env.example`) for model identifier strings.
- Compares them against `shiftwise/data/deprecations.yaml` (model → retirement date → suggested replacement, with `source_url` and `last_verified`). Seed it with the data in **Appendix B** exactly. **Do not scrape provider websites.**
- Optional `--live` flag: for OpenAI, query the official List Models API and read each model's `shutdown_date` field, which is the authoritative source. Use it to override the bundled file when it's available. Requires `OPENAI_API_KEY`; never the default.
- Output: a table of file:line, model, retirement date, days remaining, and suggested replacement.
- Exit code ≠ 0 if a retirement is within `--fail-within-days` (default 30), for CI use.
- Also flags **floating aliases** (unpinned model names that can change silently) as a warning.

### 6.10 Reporter
- **HTML:** a single self-contained file (inline CSS/JS, no CDN) with:
  - Header: from → to, verdict badge, pass rate, cost delta, latency delta.
  - Breakdown by severity and regression type.
  - Per-prompt table (sortable), drill-down into cases with side-by-side baseline vs candidate output and comparator details.
  - Auto-fix section with prompt diffs and before/after metrics.
  - Optimize mode: quality vs cost chart (inline SVG, no external libraries).
  - Clean, modern, readable design; dark/light via `prefers-color-scheme`.
- **Markdown:** a concise summary for PR comments and Slack (verdict, key numbers, top 5 regressions, fix summary).
- **JSON:** full machine-readable results.
- Reports are saved to `.shiftwise/reports/<run_id>/`.

### 6.11 GitHub Action
- `action.yml` in the repo root (composite action) that installs Shiftwise, runs `shiftwise run` with a config path, uploads the HTML report as an artifact, and posts or updates the Markdown summary as a PR comment.
- Inputs: `config`, `from`, `to`, `fail-on` (`no_go` | `high` | `critical`), `budget`.
- Example workflow in `examples/github-workflow.yml`.

---

## 7. CLI design

```
shiftwise init                         # create shiftwise.yaml + example cases interactively
shiftwise ingest <source> [--format X] [--sample N] [--out cases.jsonl]
shiftwise estimate --from A --to B     # cost estimate, no API calls
shiftwise run --from A --to B [--cases cases.jsonl] [--fix] [--repeats K] [--redact] [--yes]
shiftwise fix <run_id>                 # run auto-fix on an existing run
shiftwise apply <run_id>               # interactively apply accepted prompt fixes
shiftwise optimize --baseline A --candidates B,C,D
shiftwise scan [path] [--fail-within-days 30]
shiftwise report <run_id> [--format html|md|json] [--open]
shiftwise runs                         # list previous runs
shiftwise cache clear
```

All commands support `--config path` and `--verbose`, and use clear exit codes: 0 = ok/GO, 1 = NO_GO / threshold breached, 2 = usage/config error, 3 = budget exceeded.

---

## 8. Config file: `shiftwise.yaml`

```yaml
version: 1
project: my-app

models:
  from: openai/gpt-5           # shuts down Dec 11, 2026 (see Appendix B)
  to: openai/gpt-6.1-sol       # OpenAI's recommended replacement
  judge: anthropic/claude-sonnet-5-5
  fixer: anthropic/claude-opus-5-5
  embedding: openai/text-embedding-3-small

providers:
  local:
    type: openai_compatible
    base_url: http://localhost:11434/v1
    api_key_env: OLLAMA_API_KEY

data:
  source: ./logs/prod_sample.jsonl
  format: openai_chat
  sample: 300
  stratify_by: prompt_id

replay:
  concurrency: 8
  repeats: 1
  timeout_s: 60
  cache: true

budget:
  max_budget_usd: 10

privacy:
  redact: true
  custom_patterns:
    - name: employee_id
      regex: "EMP-\\d{6}"

comparators:
  default: [json_valid, json_structure, tool_calls, semantic, llm_judge, refusal, length]
  semantic_threshold: 0.85

prompts:                      # per-prompt overrides
  extract_invoice:
    tags: [critical]
    comparators: [json_schema, tool_calls]
    expected_schema: ./schemas/invoice.json
    monthly_calls: 120000
  summarize_ticket:
    comparators: [semantic, llm_judge, length]
    monthly_calls: 400000

fix:
  enabled: true
  max_iterations: 3
  candidates_per_iteration: 3
  holdout_ratio: 0.3
  seed: 42

verdict:
  go_threshold: 0.95
```

---

## 9. Project structure

```
shiftwise/
├── pyproject.toml
├── README.md
├── LICENSE                     # Apache-2.0
├── CHANGELOG.md
├── DECISIONS.md
├── action.yml
├── shiftwise/
│   ├── __init__.py
│   ├── cli.py
│   ├── config.py               # pydantic config models + loader
│   ├── core/
│   │   ├── models.py           # TestCase, ModelOutput, results
│   │   ├── replay.py
│   │   ├── cache.py
│   │   ├── budget.py
│   │   ├── classifier.py
│   │   └── sampling.py
│   ├── providers/
│   │   ├── base.py
│   │   ├── openai_provider.py
│   │   ├── anthropic_provider.py
│   │   ├── google_provider.py
│   │   ├── openai_compatible.py
│   │   ├── mock.py
│   │   └── pricing.py
│   ├── ingest/
│   │   ├── base.py
│   │   ├── jsonl.py
│   │   ├── openai_chat.py
│   │   ├── csv_ingest.py
│   │   ├── langfuse.py
│   │   ├── helicone.py
│   │   └── prompts_dir.py
│   ├── privacy/
│   │   └── redactor.py
│   ├── compare/
│   │   ├── base.py
│   │   ├── exact.py
│   │   ├── json_cmp.py
│   │   ├── tool_calls.py
│   │   ├── regex_cmp.py
│   │   ├── semantic.py
│   │   ├── llm_judge.py
│   │   ├── length.py
│   │   ├── refusal.py
│   │   └── perf.py             # latency + cost
│   ├── agents/
│   │   ├── fixer.py
│   │   └── prompts/
│   │       ├── fixer.md
│   │       └── judge.md
│   ├── optimize/
│   │   └── optimizer.py
│   ├── scan/
│   │   └── scanner.py
│   ├── report/
│   │   ├── html.py
│   │   ├── markdown.py
│   │   ├── json_report.py
│   │   └── templates/report.html.j2
│   ├── storage/
│   │   └── db.py               # SQLite runs/results
│   └── data/
│       ├── pricing.yaml
│       └── deprecations.yaml
├── tests/
│   ├── conftest.py
│   ├── fixtures/
│   ├── test_ingest_*.py
│   ├── test_providers_*.py
│   ├── test_compare_*.py
│   ├── test_replay.py
│   ├── test_classifier.py
│   ├── test_fixer.py
│   ├── test_optimize.py
│   ├── test_scan.py
│   ├── test_report.py
│   └── test_cli.py
└── examples/
    ├── quickstart/             # tiny demo app + cases that runs fully on MockProvider
    ├── shiftwise.yaml
    └── github-workflow.yml
```

---

## 10. Quality, security and engineering standards

- **Tests:** ≥ 85% coverage on `core/`, `compare/`, `agents/`, `ingest/`. Every comparator gets positive and negative tests. The fixer loop is tested end-to-end with `MockProvider` (inject a JSON breakage, so the fixer must produce a prompt that makes Mock return valid JSON).
- **No network in tests.** Add a pytest fixture that fails any test attempting real HTTP.
- **Security:** never log API keys or full prompts at INFO level (prompts only at DEBUG, and redacted if redaction is on). Don't execute any code from ingested data. Validate all file paths. Keep the SQLite DB and reports under `.shiftwise/` and add it to a generated `.gitignore` entry.
- **Zero telemetry.** State this in the README.
- **Determinism:** fixed seeds for sampling and holdout splits; temperature for judge/fixer configurable (default 0).
- **Errors:** friendly, actionable messages (e.g. "ANTHROPIC_API_KEY not set. Export it or set `api_key_env` in shiftwise.yaml").
- **Performance:** 300 cases × 2 models should finish in a few minutes at concurrency 8 (rate limits permitting).
- **Cross-platform:** must work on Windows, macOS and Linux (use `pathlib`, no shell-specific code).

---

## 11. README requirements

The README must include:
1. One-line pitch + a GIF/screenshot placeholder.
2. **Why** (the silent-regression problem) in 3–4 sentences.
3. A 60-second quickstart that runs **fully offline** on the `examples/quickstart` demo using `MockProvider`.
4. Real-world quickstart (set API keys, `shiftwise init`, `shiftwise run`).
5. Feature list, supported providers and ingest formats.
6. Config reference (link to `docs/config.md`).
7. Privacy section: local-first, redaction, no telemetry.
8. CI usage with the GitHub Action.
9. Roadmap + contributing guide + Apache-2.0 license.

---

## 12. Build phases (do these in order)

**Phase 1: Foundation**
- Repo scaffold, `pyproject.toml`, ruff/mypy/pytest setup, CI workflow for lint + tests.
- Core data models, config loader with validation, SQLite storage, `MockProvider`.
- `shiftwise init` and `shiftwise runs`.
- ✅ Done when: `pip install -e .` works, `shiftwise --help` works, tests pass in CI.

**Phase 2: Ingest + Replay**
- Ingestors: `jsonl`, `openai_chat`, `csv`, `prompts_dir`. Stratified sampling, dedup.
- Real providers (OpenAI, Anthropic, Google, OpenAI-compatible) with tool-call translation.
- Replay engine with async concurrency, rate limiting, cache, retries, budget guard, `estimate` command.
- ✅ Done when: `shiftwise run` on the quickstart (Mock) stores baseline + candidate outputs in SQLite.

**Phase 3: Compare + Classify + Report**
- All comparators, classifier, verdict logic.
- HTML / Markdown / JSON reporters.
- ✅ Done when: the quickstart produces a full HTML report with a verdict, and comparator tests pass.

**Phase 4: Auto-fix agent**
- Fixer loop with diagnose → propose → validate on fix + holdout → select.
- `shiftwise fix` and `shiftwise apply` with diffs and confirmation.
- Report section for fixes.
- ✅ Done when: an end-to-end Mock test shows a broken prompt getting fixed with no holdout regressions.

**Phase 5: Optimize + Scan**
- `shiftwise optimize` with Pareto chart and per-prompt routing recommendations.
- `shiftwise scan` deprecation watcher with exit codes.
- ✅ Done when: both commands work on the examples and have tests.

**Phase 6: Integrations + polish**
- Langfuse and Helicone ingestors, redactor, `--repeats` non-determinism detection.
- GitHub Action + example workflow.
- README, docs, examples, CHANGELOG. Final pass on error messages and help text.
- ✅ Done when: a new user can go from `pipx install` to an HTML report in under 5 minutes following the README.

---

## 13. Acceptance criteria (v1)

- [ ] `shiftwise run --from A --to B` works on OpenAI, Anthropic, Google and an OpenAI-compatible endpoint.
- [ ] Detects: broken JSON, schema violations, tool-call changes, new refusals, quality drops, length drift, latency/cost changes.
- [ ] Auto-fix produces minimal, validated prompt diffs and never overwrites files without confirmation.
- [ ] Cost estimate shown before spending; hard budget cap enforced.
- [ ] Runs fully offline on the demo via `MockProvider`.
- [ ] HTML report is a single self-contained file with a clear GO / GO_WITH_FIXES / NO_GO verdict.
- [ ] `optimize` ranks candidates by quality vs cost with a chart.
- [ ] `scan` finds model IDs in code and flags upcoming retirements.
- [ ] GitHub Action posts a PR comment and can fail the build.
- [ ] Test coverage ≥ 85% on core modules; no network calls in tests; CI green.

---

## 14. Future (do NOT build now, but keep the design open for it)

- Hosted version with team dashboards, scheduled re-checks and retirement-date alerts (email/Slack).
- Continuous "shadow mode": sample live production traffic and compare against a candidate model in the background.
- Automatic model routing proxy based on `optimize` recommendations.
- Multimodal (image) and multi-turn agent trajectory comparison.
- VS Code extension showing deprecation warnings inline.

---

---

## Appendix A: Seed data for `shiftwise/data/pricing.yaml`

All prices in USD per 1M tokens, standard tier, verified **2026-12-01** from the official pricing pages. Prices change often, so keep `last_verified` and `source_url` on every entry.

```yaml
last_verified: 2026-12-01
sources:
  openai: https://developers.openai.com/api/docs/pricing
  anthropic: https://platform.claude.com/docs/en/about-claude/pricing
  google: https://aistudio.google.com/docs/pricing

models:
  # ---------------- OpenAI (short context, <=272K input tokens) ----------------
  openai/gpt-6.2-astra:  {input: 8.00,  cached_input: 0.40,  output: 40.00}
  openai/gpt-6.2-sol:    {input: 2.00,  cached_input: 0.10,  output: 10.00}
  openai/gpt-6-astra:    {input: 10.00, cached_input: 1.00,  output: 50.00}
  openai/gpt-6.1-sol:    {input: 2.00,  cached_input: 0.10,  output: 10.00}
  openai/gpt-6.1-terra:  {input: 1.00,  cached_input: 0.05,  output: 5.00}
  openai/gpt-6-sol:      {input: 2.00,  cached_input: 0.20,  output: 10.00}
  openai/gpt-6-luna:     {input: 0.10,  cached_input: 0.01,  output: 0.50}
  openai/gpt-5.6-sol:    {input: 4.00,  cached_input: 0.40,  output: 20.00}
  openai/gpt-5.6-terra:  {input: 2.00,  cached_input: 0.20,  output: 12.00}
  openai/gpt-5.6-luna:   {input: 0.20,  cached_input: 0.02,  output: 1.20}
  openai/gpt-5.5:        {input: 5.00,  cached_input: 0.50,  output: 30.00}
  openai/gpt-5.4:        {input: 2.50,  cached_input: 0.25,  output: 15.00}
  openai/gpt-5.4-mini:   {input: 0.75,  cached_input: 0.075, output: 4.50}
  openai/gpt-5.4-nano:   {input: 0.20,  cached_input: 0.02,  output: 1.25}
  openai/gpt-5.2:        {input: 1.75,  cached_input: 0.175, output: 14.00}
  openai/gpt-5.1:        {input: 1.25,  cached_input: 0.125, output: 10.00}
  openai/gpt-5:          {input: 1.25,  cached_input: 0.125, output: 10.00}
  openai/gpt-5-mini:     {input: 0.25,  cached_input: 0.025, output: 2.00}
  openai/gpt-5-nano:     {input: 0.05,  cached_input: 0.005, output: 0.40}
  openai/gpt-4.1:        {input: 2.00,  cached_input: 0.50,  output: 8.00}
  openai/gpt-4.1-mini:   {input: 0.40,  cached_input: 0.10,  output: 1.60}
  openai/gpt-4o:         {input: 2.50,  cached_input: 1.25,  output: 10.00}
  openai/gpt-4o-mini:    {input: 0.15,  cached_input: 0.075, output: 0.60}
  openai/o3:             {input: 2.00,  cached_input: 0.50,  output: 8.00}

  # ---------------- Anthropic ----------------
  anthropic/claude-fable-5-2:  {input: 8.00, output: 40.00}
  anthropic/claude-opus-5-5:   {input: 4.00, output: 20.00}
  anthropic/claude-sonnet-5-5: {input: 2.00, output: 10.00}
  anthropic/claude-haiku-5-5:
    tiers:
      - {max_input_tokens: 100000, input: 0.10, output: 0.50}
      - {max_input_tokens: null,   input: 0.50, output: 2.50}
  anthropic/claude-opus-5:     {input: 5.00, output: 25.00}
  anthropic/claude-sonnet-5:   {input: 2.00, output: 10.00}
  anthropic/claude-opus-4-8:   {input: 5.00, output: 25.00}
  anthropic/claude-opus-4-7:   {input: 5.00, output: 25.00}
  anthropic/claude-opus-4-6:   {input: 5.00, output: 25.00}
  anthropic/claude-opus-4-5:   {input: 5.00, output: 25.00}
  anthropic/claude-sonnet-4-6: {input: 3.00, output: 15.00}
  anthropic/claude-haiku-4-5:  {input: 1.00, output: 5.00}

  # ---------------- Google Gemini (<=200K prompt) ----------------
  google/gemini-4-argon:   {input: 4.00, output: 20.00}   # raised from $2/$10 on Dec 1, 2026
  google/gemini-4-carbon:  {input: 4.00, output: 20.00}   # raised from $2/$10 on Dec 1, 2026
  google/gemini-4-neon:    {input: 3.00, output: 15.00}
  google/gemini-4-hydrogen: {input: 1.50, output: 7.50}
  google/gemini-3.8-flash:
    schedule:
      - {until: 2026-12-31, input: 0.75, output: 3.75}    # introductory price
      - {from: 2027-01-01, input: 1.50, output: 7.50}
  google/gemini-3.6-flash:
    schedule:
      - {until: 2026-12-31, input: 0.75, output: 3.75}
      - {from: 2027-01-01, input: 1.50, output: 7.50}
  google/gemini-3.5-flash-lite: {input: 0.30, output: 2.50}
  google/gemini-3.1-flash-lite: {input: 0.25, output: 1.50}
  google/gemini-3.1-pro-preview:
    tiers:
      - {max_input_tokens: 200000, input: 2.00, output: 12.00}
      - {max_input_tokens: null,   input: 4.00, output: 18.00}
  google/gemini-2.5-flash-lite: {input: 0.10, output: 0.40}
```

Notes for implementation:
- Gemini output prices **include thinking tokens**.
- OpenAI prices above are for ≤272K input tokens. Long-context prices are higher; add them as tiers when needed.
- Batch APIs are roughly 50% cheaper on all three providers. Support an optional `batch` price field later; not needed in v1.

---

## Appendix B: Seed data for `shiftwise/data/deprecations.yaml`

Verified **2026-12-01** from the official deprecation pages. These real, upcoming deadlines are also the best demo and marketing material for Shiftwise.

```yaml
last_verified: 2026-12-01
sources:
  openai: https://developers.openai.com/api/docs/deprecations
  anthropic: https://platform.claude.com/docs/en/about-claude/model-deprecations
  google: https://aistudio.google.com/docs/pricing

models:
  # ---------------- OpenAI: upcoming shutdowns ----------------
  - {ids: [openai/gpt-5, openai/gpt-5-2025-08-07],           shutdown: 2026-12-11, replacement: openai/gpt-6.1-sol}
  - {ids: [openai/gpt-5-mini, openai/gpt-5-mini-2025-08-07], shutdown: 2026-12-11, replacement: openai/gpt-6.1-terra}
  - {ids: [openai/gpt-5-nano, openai/gpt-5-nano-2025-08-07], shutdown: 2026-12-11, replacement: openai/gpt-6-luna}
  - {ids: [openai/gpt-5-pro, openai/gpt-5-pro-2025-10-06],   shutdown: 2026-12-11, replacement: openai/gpt-6.1-sol, note: "use reasoning.mode: pro in the Responses API"}
  - {ids: [openai/o3, openai/o3-2025-04-16],                 shutdown: 2026-12-11, replacement: openai/gpt-6.1-sol}
  - {ids: [openai/o3-pro, openai/o3-pro-2025-06-10],         shutdown: 2026-12-11, replacement: openai/gpt-6.1-sol, note: "use reasoning.mode: pro in the Responses API"}
  - {ids: [openai/gpt-4o-2024-08-06, openai/gpt-4o-2024-11-20], shutdown: 2027-01-14, replacement: openai/gpt-6-luna}
  - {ids: [openai/gpt-4o-mini-2024-07-18],                   shutdown: 2027-01-14, replacement: openai/gpt-6-luna}
  - {ids: [openai/gpt-4.1-2025-04-14],                       shutdown: 2027-01-14, replacement: openai/gpt-6-luna}
  - {ids: [openai/gpt-4.1-mini-2025-04-14],                  shutdown: 2027-01-14, replacement: openai/gpt-6-luna}
  - {ids: [openai/gpt-5.3-codex],                            shutdown: 2027-04-01, replacement: openai/gpt-6-sol}
  - {ids: [openai/gpt-5.4-nano, openai/gpt-5.4-nano-2026-03-17], shutdown: 2027-04-01, replacement: openai/gpt-6-luna}
  - {ids: [openai/gpt-5.1, openai/gpt-5.1-2025-11-13],       shutdown: 2027-04-01, replacement: openai/gpt-6-sol}

  # ---------------- OpenAI: already shut down (flag as ERROR if found in code) ----------------
  - {ids: [openai/gpt-3.5-turbo, openai/gpt-3.5-turbo-0125], shutdown: 2026-10-23, replacement: openai/gpt-5.6-terra}
  - {ids: [openai/gpt-4, openai/gpt-4-0613, openai/gpt-4-turbo, openai/gpt-4-turbo-2024-04-09, openai/gpt-4-1106-preview, openai/gpt-4o-2024-05-13], shutdown: 2026-10-23, replacement: openai/gpt-5.6-sol}
  - {ids: [openai/gpt-4.1-nano, openai/gpt-4.1-nano-2025-04-14], shutdown: 2026-10-23, replacement: openai/gpt-5.6-luna}
  - {ids: [openai/o1, openai/o1-2024-12-17, openai/o3-mini, openai/o3-mini-2025-01-31], shutdown: 2026-10-23, replacement: openai/gpt-5.6-sol}
  - {ids: [openai/o4-mini, openai/o4-mini-2025-04-16],       shutdown: 2026-10-23, replacement: openai/gpt-5.6-terra}

  # ---------------- Anthropic ----------------
  - {ids: [anthropic/claude-opus-4-5-20251101, anthropic/claude-opus-4-5], shutdown: 2027-01-22, replacement: anthropic/claude-opus-5-5}
  - {ids: [anthropic/claude-sonnet-4-5-20250929, anthropic/claude-sonnet-4-5], shutdown: 2026-11-30, replacement: anthropic/claude-sonnet-5-5}
  - {ids: [anthropic/claude-opus-4-1-20250805],              shutdown: 2026-08-05, replacement: anthropic/claude-opus-4-8}
  - {ids: [anthropic/claude-sonnet-4-20250514],              shutdown: 2026-06-15, replacement: anthropic/claude-sonnet-5-5}
  - {ids: [anthropic/claude-opus-4-20250514],                shutdown: 2026-06-15, replacement: anthropic/claude-opus-4-8}
  - {ids: [anthropic/claude-3-haiku-20240307, anthropic/claude-3-5-haiku-20241022], shutdown: 2026-04-20, replacement: anthropic/claude-haiku-4-5-20251001}
  - {ids: [anthropic/claude-3-7-sonnet-20250219, anthropic/claude-3-5-sonnet-20241022, anthropic/claude-3-5-sonnet-20240620], shutdown: 2026-02-19, replacement: anthropic/claude-sonnet-5-5}

  # ---------------- Google ----------------
  - {ids: [google/gemini-2.5-pro],   shutdown: 2026-12-01, replacement: google/gemini-3.8-flash, note: "deprecated; requests are routed to the replacement"}
  - {ids: [google/gemini-2.5-flash], shutdown: 2026-12-01, replacement: google/gemini-3.5-flash-lite, note: "deprecated; requests are routed to the replacement"}
  - {ids: [google/gemini-2.5-flash-image], shutdown: 2027-03-15, replacement: null}
```

Scanner behaviour: a shutdown date in the past → **ERROR** (requests fail, or for Google are silently re-routed to a different model, which is exactly the silent behaviour change Shiftwise exists to catch). Within `--fail-within-days` → **WARN**. Otherwise → **INFO**.

---

## Appendix C: Provider quirks the code must handle

1. **Anthropic removed sampling parameters.** In API version `2026-10-21`, `temperature`, `top_p` and `top_k` are removed and return a 400 error. The Anthropic provider must **drop these params** (with a one-time warning) when targeting that API version or newer, and the classifier must not blame the model for differences caused by lost temperature control. The judge/fixer "temperature 0" default does not apply to Anthropic models on this API version.
2. **Anthropic tokenizer change.** Claude models from 4.7 onward produce about **30% more tokens for the same text**. Cost estimates must use real token counts from API responses when available, and the `estimate` command should apply a 1.3x factor for these models when approximating. This is a real hidden cost of migrating that the report should call out.
3. **Anthropic model IDs.** Dateless IDs like `claude-sonnet-4-6` are pinned snapshots, not floating aliases. Only the 4.5 generation has short aliases that move (e.g. `claude-haiku-4-5` → latest dated snapshot). `scan` should flag those moving aliases.
4. **Anthropic US-only inference** (`inference_geo: "us"`) costs 1.1x on Claude 4.6+. Support it as an optional pricing multiplier.
5. **OpenAI Responses API vs Chat Completions.** Pro/reasoning variants of the replacement models are configured via `reasoning.mode` in the Responses API. The OpenAI provider should support both APIs (config `api: responses | chat`), defaulting to Responses for `gpt-6*` models.
6. **OpenAI long context.** Prices differ above 272K input tokens. Use tiers.
7. **Google silent re-routing.** Deprecated Gemini models may keep answering but be **routed to a different model**. The Google provider should record the model version returned in the response metadata (if present) and flag a mismatch with the requested model.
8. **Google date-based pricing.** Some Gemini prices change on a set date. The pricing module must pick the price that's in effect on the run date.
9. **Retired models.** Anthropic returns 404 `not_found_error` for retired models, and OpenAI returns an error for shut-down models. When the baseline model is retired, Shiftwise must fall back to **baseline outputs from logs** and say so clearly in the report.

---

**Start with Phase 1 now.** Before writing code, print a short plan for Phase 1 and the list of files you will create.
