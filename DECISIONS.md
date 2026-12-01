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
