# Listing the Shiftwise skill on SkillHQ

The skill is in [`skills/shiftwise-migrate/`](../skills/shiftwise-migrate/): `SKILL.md` plus two
reference files. These are the steps and copy for listing it on [SkillHQ](https://skillhq.dev/),
a marketplace for Claude Code skills.

## Before you submit

- [ ] Confirm SkillHQ's current submission rules, pricing range and payout share on their site.
      (When this was written, their site said €2–€50 per skill and an 80–85% creator share.)
- [ ] Test the skill: copy `skills/shiftwise-migrate/` to `~/.claude/skills/` and ask Claude Code
      "Is it safe to move this app from gpt-5 to gpt-6.1?" in a project that calls an LLM.
- [ ] Run the offline demo once more (`examples/quickstart`) so the screenshots are current.
- [ ] Take two screenshots: the terminal verdict table, and the HTML report.
- [ ] Decide the price (see below).

## Listing copy

**Name:** Shiftwise: safe LLM model migration

**Tagline:** Switch LLMs without breaking production: replay, compare, auto-fix, ship.

**Description:**

> Moving from gpt-5 to gpt-6.1, Sonnet 4.5 to 5.5, or any model to any other? This skill has
> Claude Code replay your real prompts on both models with the open-source Shiftwise CLI, then
> tells you exactly what breaks: invalid JSON, schema changes, missing tool calls, quality drops,
> new refusals, length, latency and cost. It proposes minimal prompt fixes, validates them on a
> holdout set, and gives a clear GO / GO_WITH_FIXES / NO_GO verdict before you ship.
>
> - Works with OpenAI, Anthropic, Gemini and any OpenAI-compatible endpoint
> - Ingests OpenAI logs, Langfuse, Helicone, CSV, or builds test cases from your code
> - Shows the cost estimate and enforces a hard budget cap
> - Redacts PII before anything reaches a provider; no telemetry
> - Finds cheaper models with per-prompt routing and monthly savings
> - Adds a CI check that fails builds using retiring models

**Tags:** llm, model-migration, evaluation, testing, openai, anthropic, gemini, ci

**Requirements:** Python 3.11+, API keys for the providers being compared.

## Pricing

The skill files are in this public, Apache-2.0 repository, so anyone can copy them for free.
A paid listing sells convenience, discoverability and updates, not exclusive access. Options:

- **Free listing:** best for reach; drives users and stars to Shiftwise itself.
- **Low price (€5–€9):** fair for a convenience purchase; expect modest sales.
- **Paid "pro" edition:** keep a richer skill (for example, extra fix playbooks per provider)
  outside this repo and sell only that.
