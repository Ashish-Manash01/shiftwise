# Ingest formats

`shiftwise ingest <source> [--format X] [--sample N] [--redact] [--out cases.jsonl]` turns any of
these into the native JSONL format. `shiftwise run` can also read them directly via `data.source`
and `data.format`. The format is auto-detected when `--format` is omitted.

When a record already contains the old model's response, it becomes the **baseline**, so the old
model is never called. That's essential when it has already been retired.

## `jsonl` (native)

One `TestCase` per line:

```json
{"prompt_id": "extract_invoice",
 "messages": [{"role": "system", "content": "Return JSON..."}, {"role": "user", "content": "Invoice INV-1..."}],
 "tools": [{"name": "get_weather", "description": "...", "parameters": {"type": "object", "properties": {}}}],
 "params": {"temperature": 0, "max_tokens": 300},
 "expected_output": "{\"invoice_number\": \"INV-1\"}",
 "expected_schema": {"type": "object"},
 "baseline_output": "logged old-model answer (string or a ModelOutput object)",
 "tags": ["critical"],
 "metadata": {"any": "thing"}}
```

Only `messages` is required. `id` is computed as a stable hash of prompt_id + inputs.
Messages may include assistant `tool_calls` (`{"id", "name", "arguments"}`) and `tool` messages
with `tool_call_id`.

## `openai_chat`

OpenAI chat-completions logs: `{"request": {...}, "response": {...}, "metadata": {...}}`, the
flat `{"model", "messages", "tools", ..., "response": {...}}` form, or `{"messages", "choices",
"usage"}`. `prompt_id` comes from `metadata.prompt_id`, `prompt_id`, `metadata.feature` or `user`;
otherwise cases are grouped by a hash of their system prompt (`sys-1a2b3c4d`). Sampling params
(`temperature`, `max_tokens`, `response_format`, ...) are kept.

## `csv`

Columns `prompt_id, system, user, expected_output`, plus optional `baseline_output` and `tags`
(semicolon-separated). Only `user` is required.

## `langfuse`

Langfuse trace/observation exports (JSON array, `{"data": [...]}`, or traces with nested
`observations`). `GENERATION` observations are used: `input` (messages, `{"messages": ...}` or a
string), `output`, `modelParameters`, `usage`, `latency`, `metadata`, `tags`. `prompt_id` comes
from `promptName`, `metadata.prompt_id` or `name`.

## `helicone`

Helicone request exports with OpenAI-format `request_body` / `response_body` (or `request.body` /
`response.body`, as objects or JSON strings). `prompt_id` comes from Helicone custom properties
(`properties.prompt_id` / `Prompt-Id`), `prompt_id` or the request's `user`. `delay_ms`,
`prompt_tokens` and `completion_tokens` fill in latency and usage.

## `prompts_dir`

For teams without logs: a folder of templates plus `cases.yaml`.

```
prompts/
  summarize_ticket.txt          # user-message template with {{variables}}
  summarize_ticket.system.txt   # optional system-message template
  cases.yaml
```

```yaml
summarize_ticket:
  - ticket: "Invoice download returns 500"
    expected_output: "Invoice downloads fail with a server error."   # optional
  - ticket: "Password reset email never arrives"
    tags: [critical]                                                  # reserved: expected_output, tags, params, id
```

Templates use plain `{{name}}` substitution; no code is executed. The auto-fixer edits the system
template (or the user template when there is no system template), and `shiftwise apply` writes the
accepted change back to that file.

## Sampling and dedup

- **Dedup** drops cases whose prompt_id, roles, tools and text match after lower-casing and
  collapsing whitespace.
- **`--sample N`** is stratified by `prompt_id` (or `data.stratify_by`): every group gets at least
  one case and the rest is proportional, with a fixed seed.
