# shiftwise.yaml cheatsheet

Full reference: https://github.com/Ashish-Manash01/shiftwise/blob/main/docs/config.md

```yaml
version: 1
project: my-app

models:
  from: openai/gpt-5                    # what runs today
  to: openai/gpt-6.1-sol                # the candidate
  judge: anthropic/claude-sonnet-5-5    # scores quality; different family than `to`
  fixer: anthropic/claude-opus-5-5      # writes prompt fixes; strongest available
  embedding: openai/text-embedding-3-small   # or local/all-MiniLM-L6-v2

providers:                              # only for self-hosted / OpenAI-compatible endpoints
  local:
    type: openai_compatible
    base_url: http://localhost:11434/v1
    api_key_env: OLLAMA_API_KEY

data:
  source: ./cases.jsonl
  format: jsonl                         # jsonl | openai_chat | csv | langfuse | helicone | prompts_dir
  sample: 300
  stratify_by: prompt_id

replay:
  concurrency: 8
  repeats: 1                            # 3 to separate real regressions from noise
  timeout_s: 60
  cache: true

budget:
  max_budget_usd: 10                    # hard cap; run aborts (exit 3) if exceeded

privacy:
  redact: true
  custom_patterns:
    - name: employee_id
      regex: "EMP-\\d{6}"

comparators:
  default: [json_valid, json_structure, tool_calls, semantic, llm_judge, refusal, length]
  semantic_threshold: 0.85

prompts:                                # keys are prompt_ids
  extract_invoice:
    tags: [critical]
    comparators: [json_schema, tool_calls]
    expected_schema: ./schemas/invoice.json
    source: ./prompts/extract_invoice.txt
    monthly_calls: 120000               # used by `optimize` for savings

fix:
  enabled: true
  max_iterations: 3
  candidates_per_iteration: 3
  holdout_ratio: 0.3
  seed: 42

verdict:
  go_threshold: 0.95
```

## Model strings

| Provider | Example | Key |
|---|---|---|
| OpenAI | `openai/gpt-6.1-sol` | `OPENAI_API_KEY` |
| Anthropic | `anthropic/claude-sonnet-5-5` | `ANTHROPIC_API_KEY` |
| Google Gemini | `google/gemini-4-neon` | `GOOGLE_API_KEY` |
| OpenAI-compatible | `ollama/llama3`, `vllm/...`, `openrouter/...` | per `providers:` entry |
| Offline mock | `mock/gold`, `mock/gold+break_json` | none |

## Comparators

`exact`, `json_valid`, `json_structure`, `json_schema`, `tool_calls`, `regex`, `semantic`,
`llm_judge`, `length`, `refusal`, `latency`, `cost`.

## CI workflow

```yaml
# .github/workflows/shiftwise.yml
name: shiftwise
on: [pull_request]
permissions: { contents: read, pull-requests: write }
jobs:
  scan:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - run: pipx install "git+https://github.com/Ashish-Manash01/shiftwise"
      - run: shiftwise scan .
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
