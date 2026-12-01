# Design decisions

Places where the spec was ambiguous, and the simplest reasonable option chosen.

## Phase 1

1. **`Message.tool_calls`** was added (default empty) so assistant turns that called tools can be
   replayed. Without it, multi-turn tool conversations can't be translated to provider formats.
2. **`ModelOutput.model` and `ModelOutput.source`** (`live` / `cache` / `log`) were added so reports
   can show where a baseline came from (important when the old model is already retired).
3. **`RunSummary` extra fields:** `cost_unknown`, `baseline_from_logs`, `notes`, `created_at`.
4. **Pass definition:** a case *passes* when its severity is `none` or `low` (low = length or
   latency drift only). `pass_rate` = passing cases / total cases.
5. **MockProvider design:** model strings are `mock/<behaviour>[+<behaviour>...]` or
   `mock/<profile>`, where profiles live in config (`providers.<name>.profiles`) and can choose
   behaviours per `prompt_id`. Most breakages have a *cure* phrase: when the prompt contains it,
   the breakage is not applied. That models "the new model needs more explicit instructions",
   which makes the auto-fix loop testable end to end without any LLM. `mock/judge` and
   `mock/fixer` implement deterministic judge and fixer behaviour. Mock latency is simulated
   (no sleeping) so tests stay fast.
6. **No-network guard:** blocks every httpx transport and any non-loopback socket connect.
   Loopback stays allowed because asyncio on Windows uses loopback sockets internally.
7. **Workspace:** `.shiftwise/` sits next to the config file (or in the CWD) and contains its own
   `.gitignore` with `*`. `shiftwise init` also adds `.shiftwise/` to the project `.gitignore`.
8. **mypy:** strict on `shiftwise.core.*` as specified, normal checking elsewhere.
   `ignore_missing_imports` is used instead of adding `types-PyYAML`, to avoid an unlisted dependency.
9. **Run ids** look like `20261201-153012-ab12cd`: sortable and readable. Commands accept
   `latest` or any unique prefix.

## Phase 2

10. **`ModelOutput.cached_input_tokens`** added so costs use the cached-input price when providers
    report cache hits.
11. **Dedup** treats cases as near-identical when prompt_id, roles, tool names and message text
    match after lower-casing and collapsing whitespace.
12. **Stratified sampling:** one case per group first, then the remainder is allocated
    proportionally (largest remainder). If `--sample N` is smaller than the number of groups,
    one case per group is returned anyway (with a warning) so no prompt is silently dropped.
13. **Anthropic API version** defaults to `2026-10-21` (sent as the `anthropic-version` header),
    so temperature/top_p/top_k are dropped by default. Set `providers.anthropic.api_version` to an
    older version to keep them.
14. **OpenAI-compatible endpoints** don't need an API key (local servers); a placeholder is sent
    when the env var is unset. Built-in names: `ollama`, `vllm`, `openrouter`.
15. **Errors vs aborts during replay:** provider failures (after retries) become
    `ModelOutput.error` and are classified as `ERROR`. Missing API keys, unknown providers or
    models, and budget overruns abort the run.
16. **Config additions (before the Phase 2 freeze):** `optimize` (baseline, candidates,
    min_prompt_pass_rate), `prompts.<id>.source` (file `shiftwise apply` may write to),
    `prompts.<id>.must_match/must_not_match`, comparator thresholds under `comparators`,
    `verdict.severity_overrides`, `providers.<name>.rate_limit_rps|max_retries|profiles|api|api_version|inference_geo`,
    `pricing` overrides and `judge_temperature`.
17. **Latency:** providers measure wall time unless they report it (MockProvider simulates it).

## Phase 3

18. **`exact`** compares text after trimming surrounding whitespace (plus identical tool calls);
    trailing newlines are noise, not a behaviour change.
19. **No double counting:** `json_structure` skips unparseable output and `json_schema` defers
    to `json_valid` when both are enabled, so one broken JSON reply is one `FORMAT_BROKEN`.
20. **`json_structure`** compares type skeletons (keys, JSON types, nesting; list elements merged
    so list length/order don't matter). Different values with the same shape pass.
21. **Tool-call arguments** are "structurally equivalent" when keys match and values match after
    normalisation (strings trimmed + lower-cased, ints == floats).
22. **LLM judge scoring:** the judge scores both responses 0–10. The candidate's relative score is
    `min(1, candidate / baseline)` per ordering, averaged over both orderings (position swap).
    Pass threshold 0.7; below 0.4 → `high`, 0.4–0.7 → `medium`. A reference answer
    (`expected_output`) is shown to the judge when present. Unparseable judge replies skip the
    comparator for that case instead of counting as a regression.
23. **Broken JSON on non-critical prompts is `high`**; on prompts tagged `critical` it's
    `critical` (spec lists only the critical case explicitly).
24. **Latency** fails only when *both* the ratio (>2x) and absolute delta (>500 ms) are exceeded,
    and is skipped for logged baselines (their latency isn't comparable). **Cost** never fails;
    it is informational.
25. **Dropped sampling params (Appendix C.1):** when the candidate API dropped temperature/top_p/top_k
    that the case set, `QUALITY_DROP` is downgraded one severity level and a note is added.
26. **Errors on the baseline side** (e.g. a retired model with no logged output) are classified
    `ERROR`/critical, because the case can't be verified.
27. **Semantic embeddings** are called directly (not through the cache/budget); their cost is
    negligible next to completions and isn't tracked.

## Phase 4

28. **What the fixer edits:** the system prompt (from the system-template file for prompts_dir
    cases), or the user-message template when a prompts_dir case has no system template. For logs
    without a system prompt the fixer may *add* one. If cases sharing a prompt_id have different
    system prompts, the most common one is fixed and the rest are skipped (counted in `skipped_cases`).
29. **Fix/holdout split:** all cases of a prompt are split with `fix.seed` and `fix.holdout_ratio`.
    The fixer only sees examples from the fix set. Each revision is validated on the whole fix set
    plus the holdout. Any revision that turns a previously passing holdout case into a failure is
    rejected outright. A fix is `resolved` when every case of the prompt passes.
30. **Selection:** best combined score (fix pass rate + holdout pass rate); ties keep the earlier
    (smaller) prompt. The loop stops when everything passes, no revision improves, budget runs out,
    or `max_iterations` is reached. Suggested `params` are validated together with the prompt.
31. **Revisions must keep every `{{variable}}`** of the original prompt; others are rejected.
32. **Verdict with fixes:** cases that pass with the selected revision are marked `fixed`. If every
    high/critical case is fixed, the verdict is `GO_WITH_FIXES`. Pass rate stays the *pre-fix* rate.
33. **Prompts with only `ERROR` regressions are not sent to the fixer:** provider errors aren't
    prompt problems.
34. **`shiftwise apply`** edits only `prompts.<id>.source` (or the prompts_dir template file), only
    inside the project directory, and only when the original prompt text appears in it exactly once
    (so prompts embedded in code are replaced in place). It shows the diff and asks for each fix;
    `--yes` is the explicit opt-out. Parameter suggestions are printed, never written.

## Phase 5

35. **Optimize quality score** = pass rate, averaged with the mean LLM-judge score when the judge
    ran. The baseline is the reference (quality 1.0). The Pareto frontier excludes models with
    unknown cost.
36. **Per-prompt routing:** the cheapest candidate whose pass rate on that prompt is at least
    `optimize.min_prompt_pass_rate` (default 0.95) *and* is cheaper than the baseline; otherwise
    keep the baseline. Monthly savings = (baseline − recommended avg cost per call) × `monthly_calls`.
37. **Optimize runs** are stored with `kind = "optimize"`. The summary/verdict describe the
    best-quality candidate, and the full ranking lives in run metadata, so `shiftwise report`
    can regenerate the chart.
38. **Scan file types:** the spec's list plus `.tsx/.jsx/.mjs/.cjs/.yml`. Vendor/build
    directories are skipped, and so are files over 2 MB.
39. **Floating aliases:** ids ending in `-latest`, the Claude 4.5 short aliases (Appendix C.3),
    and undated ids for which a dated snapshot appears in the retirement table (e.g. `gpt-4o`).
    Aliases are warnings only: they never fail the build.
40. **Scan exit code:** 1 when any referenced model is already retired (ERROR) or retires within
    `--fail-within-days` (WARN). `--live` failures fall back to the bundled table with a warning.

## Phase 6

41. **Langfuse:** only `GENERATION` observations are used (nested trace exports are flattened);
    `prompt_id` = `promptName` → `metadata.prompt_id` → `name`.
42. **Helicone:** reuses the OpenAI-chat translation on `request_body`/`response_body` (objects or
    JSON strings); `prompt_id` comes from custom properties.
43. **Redaction** runs before anything is sent or stored. Case ids are kept (they're truncated
    hashes) so runs stay traceable. Raw provider payloads on logged baselines are dropped because
    they can hold PII. Card numbers must pass the Luhn check, and IPv4 matches can't sit inside
    longer dotted numbers (version strings).
44. **Non-determinism (`--repeats K`):** if some repeats pass and others fail, the case gets
    `NONDETERMINISTIC` plus the failing types. Severity is `low` when most repeats pass (likely
    noise), otherwise the worst repeat's severity.
45. **GitHub Action** is a composite action. It fails the job per `fail-on`
    (`no_go` | `high` | `critical`), always uploads the report, writes the Markdown to the job
    summary, and updates a single PR comment found by the `<!-- shiftwise-report -->` marker.
    Usage/config/budget errors (exit ≥ 2) fail immediately.
46. **Windows consoles:** stdout/stderr are reconfigured with `errors="replace"` so legacy code
    pages (cp1252) print `?` instead of crashing on `→` or emoji in reports.
