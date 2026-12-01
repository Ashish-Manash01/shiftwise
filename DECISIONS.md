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
