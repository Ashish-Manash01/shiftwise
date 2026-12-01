# `shiftwise.yaml` reference

Shiftwise looks for `shiftwise.yaml` in the current directory (override with `--config`). Relative
paths in the file are resolved against the file's own directory. Unknown keys are rejected with a
clear error, so typos don't silently do nothing.

CLI flags (`--from`, `--to`, `--cases`, `--sample`, `--repeats`, `--budget`, `--redact`, `--fix`)
override the matching config values for one run.

## `version` and `project`

```yaml
version: 1            # required to be 1
project: my-app       # display name
```

## `models`

Model strings are `provider/model-name`.

| Key | Purpose |
|---|---|
| `from` | The current model (baseline). Optional if every case has a logged baseline output. |
| `to` | The candidate model. |
| `judge` | Model for the `llm_judge` comparator. Should differ from `to` (a warning is printed if not). |
| `fixer` | Model used by the auto-fix agent. |
| `embedding` | Embedding model for the `semantic` comparator: `openai/...`, `google/...` or `local/<sentence-transformers model>`. |

## `providers`

Built-in provider names work without configuration: `openai`, `anthropic`, `google`, `mock`, and
the OpenAI-compatible shortcuts `ollama` (`localhost:11434`), `vllm` (`localhost:8000`) and
`openrouter`. Declare a provider to customise it or to add a new OpenAI-compatible endpoint:

```yaml
providers:
  local:                          # used as  local/<model>
    type: openai_compatible       # openai | anthropic | google | openai_compatible | mock
    base_url: http://localhost:11434/v1
    api_key_env: OLLAMA_API_KEY   # optional for local servers
    rate_limit_rps: 5             # token-bucket limit, requests/second
    max_retries: 3                # retries on 429/5xx/timeouts, exponential backoff
  openai:
    type: openai
    api: chat                     # responses | chat (default: responses for gpt-6*, chat otherwise)
  anthropic:
    type: anthropic
    api_version: "2026-10-21"     # from this version temperature/top_p/top_k are dropped (with a warning)
    inference_geo: us             # US-only inference: 1.1x price on Claude 4.6+
  mock:
    type: mock
    profiles:                     # mock/<profile>
      candidate:
        default: [gold]
        latency_ms: 350
        by_prompt:
          extract_invoice: [break_json]
```

API keys are read only from environment variables (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`,
`GOOGLE_API_KEY`, or `api_key_env`).

**Mock behaviours** (combine with `+`, e.g. `mock/gold+break_json+slow`): `gold`, `echo`,
`break_json`, `fence_json`, `rename_keys`, `drop_tools`, `change_tool_args`, `verbose`, `terse`,
`refuse`, `error`, `slow`, `paraphrase`, `flaky`. Most breakages are "cured" when the prompt
contains an explicit instruction (e.g. "respond with valid JSON only"), which is how the
auto-fixer is tested offline. `mock/judge` and `mock/fixer` are deterministic judge/fixer models.

## `data`

```yaml
data:
  source: ./logs/prod_sample.jsonl   # file or directory (prompts_dir)
  format: openai_chat                # jsonl | openai_chat | csv | langfuse | helicone | prompts_dir (auto-detected if omitted)
  sample: 300                        # stratified sample size
  stratify_by: prompt_id             # or any metadata key
  dedup: true                        # drop near-identical cases
  seed: 42                           # sampling seed
```

## `replay`

```yaml
replay:
  concurrency: 8      # max in-flight calls
  repeats: 1          # run each candidate call K times to detect non-determinism
  timeout_s: 60       # per call
  cache: true         # SQLite response cache in .shiftwise/cache.db (--no-cache to bypass)
```

## `budget`

```yaml
budget:
  max_budget_usd: 10   # `run` asks for confirmation if the estimate exceeds this (unless --yes),
                       # and aborts with exit code 3 if actual spend exceeds it
```

## `privacy`

```yaml
privacy:
  redact: true
  custom_patterns:
    - name: employee_id
      regex: "EMP-\\d{6}"
```

Built-in patterns: emails, phone numbers (including Indian `+91`), Luhn-valid card numbers, API
keys (OpenAI, Anthropic, Google, GitHub, Slack, AWS, Hugging Face) and IPv4 addresses. Values become
stable placeholders (`<EMAIL_1>`), so equal values stay equal and comparisons still work.

## `comparators`

```yaml
comparators:
  default: [json_valid, json_structure, tool_calls, semantic, llm_judge, refusal, length]
  semantic_threshold: 0.85    # cosine similarity
  judge_threshold: 0.7        # relative judge score
  length_min_ratio: 0.5
  length_max_ratio: 2.0
  latency_max_ratio: 2.0      # latency fails only if BOTH ratio and delta are exceeded
  latency_min_delta_ms: 500
  tool_order_matters: true
  must_match: []              # regex comparator (global)
  must_not_match: []
```

`latency` and `cost` always run. Available comparators: `exact`, `json_valid`, `json_structure`,
`json_schema`, `tool_calls`, `regex`, `semantic`, `llm_judge`, `length`, `refusal`, `latency`, `cost`.

## `prompts`

Per-prompt overrides, keyed by `prompt_id`:

```yaml
prompts:
  extract_invoice:
    tags: [critical]                       # broken JSON/schema becomes critical
    comparators: [json_schema, tool_calls] # replaces comparators.default for this prompt
    expected_schema: ./schemas/invoice.json  # or an inline JSON schema mapping
    monthly_calls: 120000                  # used by `optimize` for savings projections
    source: ./prompts/extract_invoice.txt  # file `shiftwise apply` may update (after confirmation)
    must_match: ["\"total\""]
    must_not_match: ["(?i)as an ai"]
```

## `fix`

```yaml
fix:
  enabled: false                 # true = run the fixer on every `run` (same as --fix)
  max_iterations: 3
  candidates_per_iteration: 3
  holdout_ratio: 0.3             # share of each prompt's cases held out for validation
  seed: 42
  temperature: 0.0
```

## `optimize`

```yaml
optimize:
  baseline: openai/gpt-5          # default: models.from
  candidates: [openai/gpt-6.1-terra, openai/gpt-6-luna, google/gemini-3.5-flash-lite]
  min_prompt_pass_rate: 0.95      # a prompt is "safe" on a model at or above this
```

## `verdict`

```yaml
verdict:
  go_threshold: 0.95              # GO needs no high/critical regressions and pass rate >= this
  severity_overrides:             # change the default severity of a regression type
    LENGTH_DRIFT: medium
```

Default severities: **critical**: errors, broken JSON/schema on `critical`-tagged prompts, missing
tool calls. **High**: schema violations, tool-call changes, new refusals, judge score < 0.4.
**Medium**: quality drops (judge 0.4–0.7, semantic below threshold, exact/regex mismatch).
**Low**: length or latency drift, and non-determinism where most repeats pass. A case *passes*
when its severity is `none` or `low`.

## `pricing`

Override or add prices (USD per 1M tokens). Same schema as the bundled table:

```yaml
pricing:
  openai/my-finetune: {input: 3.00, cached_input: 1.50, output: 12.00}
  google/gemini-x:
    tiers:
      - {max_input_tokens: 200000, input: 2.00, output: 12.00}
      - {max_input_tokens: null,   input: 4.00, output: 18.00}
  google/gemini-y:
    schedule:
      - {until: 2026-12-31, input: 0.75, output: 3.75}
      - {from: 2027-01-01, input: 1.50, output: 7.50}
```

## `judge_temperature`

Temperature for judge calls (default `0`). Ignored by Anthropic models on API `2026-10-21`+, which
no longer accept sampling parameters.
