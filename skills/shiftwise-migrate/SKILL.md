---
name: shiftwise-migrate
description: Safely switch an app from one LLM to another (e.g. gpt-5 to gpt-6.1, Claude Sonnet 4.5 to 5.5, any provider to any other) by replaying real prompts on both models with the open-source Shiftwise CLI, measuring what breaks (JSON, schema, tool calls, quality, refusals, length, latency, cost), auto-fixing prompts and giving a GO / NO_GO verdict. Use when the user wants to upgrade, downgrade or change an LLM model, asks whether a new model is safe to ship, needs to migrate off a retiring or deprecated model, wants a cheaper model without losing quality, or wants CI to catch retiring model ids.
---

# Shiftwise model migration

Turn "change the model name and hope" into a measured decision. You drive the
[Shiftwise](https://github.com/Ashish-Manash01/shiftwise) CLI (Apache-2.0, local-first, no
telemetry): it replays the user's prompts on the old and new model, compares every output,
classifies regressions, proposes validated prompt fixes, and returns a verdict.

Work through the steps in order. Stop and ask the user only where a step says so.

## 1. Install and orient

```bash
shiftwise --version || pipx install "git+https://github.com/Ashish-Manash01/shiftwise"
```

Fall back to `pip install "git+https://github.com/Ashish-Manash01/shiftwise"` if `pipx` is
missing. Python 3.11+ is required.

Then find what the app uses today:

```bash
shiftwise scan .
```

This lists every model id in the code, flags retired or soon-retiring models and floating
aliases. Use it to fill in `models.from`, and tell the user about any retirement dates it reports.

If the user just wants to see Shiftwise work, run the offline demo instead (no keys, no cost):
copy `examples/quickstart` from the repo, then `shiftwise run --yes` and `shiftwise run --yes --fix`.

## 2. Confirm the migration with the user

Ask, in one message, only for what you could not infer:

- **From / to models** as `provider/model` (e.g. `openai/gpt-5` to `openai/gpt-6.1-sol`).
- **Budget cap in USD** for this run (default: 10).
- **Data source** (step 4), if more than one is plausible.

Never pick the target model for the user without saying so. If they want "the cheapest model
that still works", go to step 8 (`optimize`) instead of guessing.

## 3. Keys and config

API keys come from environment variables only. Check, don't print them:

```bash
for k in OPENAI_API_KEY ANTHROPIC_API_KEY GOOGLE_API_KEY; do [ -n "${!k}" ] && echo "$k set"; done
```

Ask the user to export any missing key for a provider they chose. Never write keys into files.

Create the config, then edit it:

```bash
shiftwise init --yes
```

Set in `shiftwise.yaml` (full cheatsheet: `references/config.md`):

- `models.from`, `models.to`
- `models.judge`: a strong model from a **different family** than `models.to`
- `models.fixer`: the strongest model available
- `models.embedding`: an OpenAI/Google embedding model or `local/all-MiniLM-L6-v2` (Anthropic has
  no embeddings API)
- `budget.max_budget_usd`
- Per-prompt rules under `prompts:` for anything that returns JSON or calls tools (step 4)

## 4. Bring real data

Prefer real traffic. If the logs contain the old model's answers, those become the baseline, so a
retired model never needs to be called.

| The user has | Run |
|---|---|
| OpenAI-format request/response logs | `shiftwise ingest logs.jsonl --format openai_chat --sample 300 --redact -o cases.jsonl` |
| Langfuse / Helicone export | `shiftwise ingest export.json --format langfuse` (or `helicone`) `-o cases.jsonl` |
| CSV (`prompt_id, system, user, expected_output`) | `shiftwise ingest examples.csv --format csv -o cases.jsonl` |
| Only prompt templates | folder of `name.txt` with `{{variables}}` + `cases.yaml`, `--format prompts_dir` |
| Nothing | Build `cases.jsonl` from the prompts in the code (see below) |

Then set `data.source: ./cases.jsonl`.

**No data?** Find each LLM call in the codebase, give it a `prompt_id`, and write 20-50 realistic
cases per prompt as JSONL, one per line:

```json
{"prompt_id": "extract_invoice", "messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}], "params": {"temperature": 0}, "expected_output": "..."}
```

Cover real variety (languages, edge cases, empty inputs). Tell the user the cases are synthetic.

For every prompt that must return JSON or call tools, add rules so breakage is caught as critical:

```yaml
prompts:
  extract_invoice:
    tags: [critical]
    comparators: [json_valid, json_structure, json_schema]
    expected_schema: ./schemas/invoice.json
    source: ./prompts/extract_invoice.txt   # lets `shiftwise apply` edit this file
```

**Privacy:** if the data may hold personal information, use `--redact` (or
`privacy.redact: true`). It replaces emails, phones, card numbers, keys and IPs before anything
reaches a provider.

## 5. Estimate, then run

```bash
shiftwise estimate
```

Show the user the estimated cost. If it exceeds the budget, ask before going on, or reduce
`--sample`. Then:

```bash
shiftwise run --yes --fix
```

Add `--repeats 3` when results look noisy; flaky cases are then marked `NONDETERMINISTIC`.
Exit codes: `0` GO / GO_WITH_FIXES, `1` NO_GO, `2` config error, `3` budget exceeded.

## 6. Read and explain the results

Read `.shiftwise/reports/<run_id>/report.md` (or `report.json` for detail). How to interpret
every field: `references/reading-results.md`.

Report to the user, briefly:

1. **Verdict** (GO / GO_WITH_FIXES / NO_GO) and pass rate.
2. **What broke**, per prompt, worst first, with one real example output for each critical issue.
3. **What the auto-fixer fixed**, and what is still broken.
4. **Cost and latency change** (baseline vs candidate).
5. **Recommendation**: ship, apply fixes then ship, or don't switch (and what to try instead).

Offer `shiftwise report latest --open` for the HTML report.

## 7. Apply fixes (only with consent)

Show the proposed diffs from `.shiftwise/fixes/<prompt_id>.md` and ask before changing files.
Then:

```bash
shiftwise apply latest
```

If a prompt lives inline in code instead of a file, edit that string yourself using the fix
text, and show the diff. Then change the model id in the code and re-run step 5 to confirm the
verdict holds.

## 8. Optional: cheaper models and CI

Rank alternatives on quality vs cost, with per-prompt routing and monthly savings (set
`monthly_calls` per prompt for savings figures):

```bash
shiftwise optimize --candidates openai/gpt-6.1-terra,google/gemini-3.5-flash-lite --yes
```

Guard the repo against future retirements and regressions: add `shiftwise scan .` to CI (exits
1 if a model retires within 30 days; `--fail-within-days N` to change), and/or the Shiftwise
GitHub Action, which posts the report as a PR comment. See `references/config.md` for the
workflow snippet.

## Rules

- Never call a paid API without showing the estimate first, and never raise the budget yourself.
- Never edit prompt files or switch the model id in code without the user's go-ahead.
- Never claim a model is safe from a NO_GO run, or from synthetic data alone without saying so.
- Pricing comes from Shiftwise's bundled table; unknown models show "cost unknown". Don't guess
  prices; add them under `pricing:` only from the provider's official page.
- `.shiftwise/` holds runs, cache and reports; it is git-ignored. Re-runs hit the cache; use
  `--no-cache` to force fresh calls.
