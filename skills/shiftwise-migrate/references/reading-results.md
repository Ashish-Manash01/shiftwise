# Reading Shiftwise results

Reports live in `.shiftwise/reports/<run_id>/`: `report.html` (for people), `report.md` (for PRs
and quick reading), `report.json` (everything). `latest` works anywhere a run id is expected.

## Verdict

| Verdict | Meaning | Tell the user |
|---|---|---|
| `GO` | No high/critical regressions and pass rate >= `verdict.go_threshold` (default 95%) | Safe to switch |
| `GO_WITH_FIXES` | Remaining issues are medium/low, or every serious one was fixed by the auto-fixer | Apply the fixes, then switch |
| `NO_GO` | Unresolved high/critical regressions | Don't switch yet; explain what breaks |

Note: after `--fix`, the pass rate shown is still the **pre-fix** pass rate; the `auto-fix`
column and the verdict reflect the fixes. Re-run after `apply` to see the new pass rate.

## Severity

A case **passes** at severity `none` or `low`.

- **critical**: errors; broken JSON or schema on prompts tagged `critical`; missing tool calls
- **high**: schema violations, changed tool calls, new refusals, judge score < 0.4
- **medium**: quality drops
- **low**: length or latency drift; flaky-but-mostly-passing cases

## Regression types

| Type | What happened | Usual fix |
|---|---|---|
| `FORMAT_BROKEN` | Output is not valid JSON (prose around it, code fences, trailing text) | Demand "only the JSON object, no prose or code fences"; use structured output / JSON mode |
| `SCHEMA_VIOLATION` | Valid JSON, wrong keys or types | Spell out each key and its type; give one example |
| `TOOL_CALL_MISSING` | Model answered in text instead of calling the tool | Say when the tool must be called; set tool_choice if the API supports it |
| `TOOL_CALL_CHANGED` | Different tool or arguments | Clarify argument formats and when to use which tool |
| `QUALITY_DROP` | Judge rates the new answer worse | Inspect examples; often instructions the old model inferred |
| `NEW_REFUSAL` | New model refuses where the old one didn't | Add legitimate context to the system prompt |
| `LENGTH_DRIFT` | Much longer or shorter output | State a length limit ("at most 2 sentences") |
| `LATENCY_REGRESSION` | Slower | Consider a faster tier; check reasoning-effort settings |
| `ERROR` | API error | Check model id, key, rate limits, params the new model removed |
| `NONDETERMINISTIC` | Fails only on some repeats | Lower temperature, or accept as noise |

## report.json fields

- `summary`: `verdict`, `pass_rate`, `total_cases`, `by_severity`, `by_regression_type`,
  `by_prompt`, `cost_baseline_usd`, `cost_candidate_usd`, `latency_p50_ms`, `latency_p95_ms`,
  `cost_unknown`, `baseline_from_logs`, `notes`
- `results[]` (one per case): `prompt_id`, `baseline`, `candidate` (the two outputs),
  `comparisons` (each comparator's result and details), `regression_types`, `severity`,
  `fixed`, `notes`
- `fixes`: proposed prompt edits and their holdout validation
- `optimize`: present only for `shiftwise optimize` runs

To show the user a concrete failure, pick a `results[]` entry with the worst `severity` and quote
a short excerpt of `baseline` vs `candidate`.

## Exit codes

`0` GO or GO_WITH_FIXES · `1` NO_GO or threshold breached · `2` usage/config error ·
`3` budget exceeded or declined.

## Common problems

| Problem | Fix |
|---|---|
| `OPENAI_API_KEY not set` | Export it in the same shell, or set `api_key_env` for the provider |
| `cost unknown` | Model not in the price table; add it under `pricing:` from the official page |
| `semantic comparator skipped` | Set `models.embedding` |
| `llm_judge skipped` | Set `models.judge` (warning if it equals the candidate) |
| Baseline errors, "model is probably retired" | Use logs that contain the old model's answers |
| Exit code 3 | Budget cap hit: raise `budget.max_budget_usd` or use `--sample` |
| Identical results on re-run | Response cache: `--no-cache` or `shiftwise cache clear` |
| `apply` says the source file is unknown | Set `prompts.<id>.source`, or edit the prompt by hand from `.shiftwise/fixes/` |
