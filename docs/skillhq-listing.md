# Listing the Shiftwise skill on SkillHQ

The skill is in [`skills/shiftwise-migrate/`](../skills/shiftwise-migrate/): `SKILL.md`, `README.md` and two
reference files. These are the steps and copy for listing it on [SkillHQ](https://skillhq.dev/),
a marketplace for Claude Code skills.

## Publish from the command line

The listing is live at [skillhq.dev/skills/manash](https://skillhq.dev/skills/manash) (€9,
category `development`). These are the steps that published it.

1. **Get the repo.** Any local clone works; the listing doesn't depend on it afterwards.

   ```bash
   git clone https://github.com/Ashish-Manash01/shiftwise
   cd shiftwise
   ```

2. **Install the SkillHQ CLI and log in.** Follow the install command on
   [skillhq.dev/become-seller](https://skillhq.dev/become-seller), then check `skillhq --help` for
   the login command.

3. **Validate.** Expect "Ready to publish!" and 4 files (`SKILL.md`, `README.md` and two
   reference files).

   ```bash
   skillhq validate ./skills/shiftwise-migrate
   ```

4. **Publish.** `--price` and `--category` are required.

   ```bash
   skillhq publish ./skills/shiftwise-migrate --price 9 --category development
   ```

5. **Ship an update** after changing the skill (merge to `main` first):

   ```bash
   git pull
   skillhq publish ./skills/shiftwise-migrate --update
   ```

### Errors seen while publishing

| Error | Fix |
|---|---|
| `required option '--price <amount>' not specified` | Add `--price 9` (or the price you want) |
| `required option '--category <category>' not specified` | Add `--category development` |
| `README.md not found at root or in a single top-level directory` | The skill folder needs `README.md`; `git pull` to get it |

### Deleting the local copy

The SkillHQ listing and the GitHub repo don't depend on your local folder. Before deleting it,
check that `git status` shows no changes of your own and everything is merged to `main`. Then,
on Windows `cmd`:

```bash
cd C:\Users\<you>
rmdir /s /q shiftwise
```

Clone again whenever you need to ship an update.

## Before re-listing or editing the listing

- [ ] Test the skill: copy `skills/shiftwise-migrate/` to `~/.claude/skills/` and ask Claude Code
      "Is it safe to move this app from gpt-5 to gpt-6.1?" in a project that calls an LLM.
- [ ] Run the offline demo (`examples/quickstart`) so screenshots are current.
- [ ] Screenshots: the terminal verdict table, and the HTML report.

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
