"""Auto-fix agent: diagnose -> propose -> validate on fix + holdout sets -> select.

For each ``prompt_id`` with regressions, a fixer model proposes minimal prompt revisions.
Each revision is replayed on the candidate model against the fix set and a seeded holdout
set, then compared with the baseline exactly like a normal run. A revision that breaks any
previously passing holdout case is rejected, which prevents overfitting.

User files are never touched here: fixes are written to ``.shiftwise/fixes/<prompt_id>.md``
and only applied by ``shiftwise apply`` after confirmation.
"""

from __future__ import annotations

import difflib
import json
import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, Any

from shiftwise.compare.base import CompareContext
from shiftwise.core.budget import BudgetExceededError
from shiftwise.core.models import SEVERITY_ORDER, CaseResult, Message, TestCase
from shiftwise.core.sampling import split_holdout
from shiftwise.ingest.prompts_dir import VAR_RE, render, template_vars
from shiftwise.storage.db import workspace_dir

if TYPE_CHECKING:
    from rich.console import Console

    from shiftwise.pipeline import Context

log = logging.getLogger("shiftwise.fixer")
_JSON_OBJ = re.compile(r"\{.*\}", re.DOTALL)
MAX_FAILING_EXAMPLES = 5
MAX_PASSING_EXAMPLES = 3


@lru_cache(maxsize=1)
def fixer_system_prompt() -> str:
    """The versioned fixer instructions from ``agents/prompts/fixer.md``."""
    text = (
        resources.files("shiftwise.agents").joinpath("prompts/fixer.md").read_text(encoding="utf-8")
    )
    return re.sub(r"<!--.*?-->\s*", "", text, flags=re.DOTALL).strip()


# --------------------------------------------------------------------------- prompt units
@dataclass
class PromptUnit:
    """The editable prompt for one ``prompt_id``.

    ``kind`` is ``system`` (the system message, possibly from a template file) or ``template``
    (the user-message template of a prompts_dir case).
    """

    prompt_id: str
    kind: str
    text: str
    is_template: bool = False
    source_path: str | None = None
    cases: list[TestCase] = field(default_factory=list)
    skipped: int = 0


def prompt_unit(prompt_id: str, cases: list[TestCase], source: str | None = None) -> PromptUnit:
    """Work out what to edit for a prompt and which cases share it."""
    first = cases[0]
    sys_tpl = first.metadata.get("system_template_path")
    user_tpl = first.metadata.get("template_path")
    if sys_tpl:
        text = Path(sys_tpl).read_text(encoding="utf-8")
        return PromptUnit(prompt_id, "system", text, True, source or sys_tpl, list(cases))
    if first.system_prompt() is None and user_tpl:
        text = Path(user_tpl).read_text(encoding="utf-8")
        return PromptUnit(prompt_id, "template", text, True, source or user_tpl, list(cases))
    # Plain system prompt (from logs/CSV/JSONL). Cases with a different system prompt are skipped.
    systems = Counter(c.system_prompt() or "" for c in cases)
    text, _ = systems.most_common(1)[0]
    same = [c for c in cases if (c.system_prompt() or "") == text]
    return PromptUnit(
        prompt_id, "system", text, False, source, same, skipped=len(cases) - len(same)
    )


def apply_revision(
    case: TestCase, unit: PromptUnit, new_text: str, params: dict[str, Any] | None = None
) -> TestCase:
    """Return a copy of ``case`` using ``new_text`` as its prompt (and merged params)."""
    variables = case.metadata.get("variables", {})
    rendered = render(new_text, variables) if unit.is_template else new_text
    msgs = [m.model_copy() for m in case.messages]
    if unit.kind == "system":
        idx = next((i for i, m in enumerate(msgs) if m.role == "system"), None)
        if idx is None:
            msgs.insert(0, Message(role="system", content=rendered))
        else:
            msgs[idx] = Message(role="system", content=rendered)
    else:
        idx = next(i for i, m in enumerate(msgs) if m.role == "user")
        msgs[idx] = Message(role="user", content=rendered)
    new_params = {**case.params, **(params or {})}
    return case.model_copy(update={"messages": msgs, "params": new_params, "id": case.id})


def unified_diff(old: str, new: str, name: str) -> str:
    """Unified diff of two prompt versions."""
    return "".join(
        difflib.unified_diff(
            [line + "\n" for line in old.splitlines()],
            [line + "\n" for line in new.splitlines()],
            fromfile=f"{name} (current)",
            tofile=f"{name} (proposed)",
        )
    ).rstrip("\n")


# --------------------------------------------------------------------------- fixer request
def _short(text: str | None, n: int = 600) -> str:
    text = text or ""
    return text if len(text) <= n else text[:n] + "..."


def failure_record(case: TestCase, r: CaseResult) -> dict[str, Any]:
    """Compact description of one failing case for the fixer model."""
    rec: dict[str, Any] = {
        "case_id": case.id,
        "input": _short(case.last_user_text(), 400),
        "regression_types": r.regression_types,
        "old_model_output": _short(r.baseline.text) or r.baseline.tool_calls,
        "new_model_output": _short(r.candidate.text) or r.candidate.tool_calls or r.candidate.error,
        "failed_checks": {c.comparator: c.details for c in r.comparisons if not c.passed},
    }
    length = next((c for c in r.comparisons if c.comparator == "length"), None)
    if length is not None:
        rec["length_direction"] = length.details.get("direction")
    return rec


def build_fixer_case(
    unit: PromptUnit,
    current: str,
    failing: list[tuple[TestCase, CaseResult]],
    passing: list[tuple[TestCase, CaseResult]],
    n_revisions: int,
) -> TestCase:
    """The TestCase sent to the fixer model."""
    failures = [failure_record(c, r) for c, r in failing[:MAX_FAILING_EXAMPLES]]
    examples = [
        {
            "input": _short(c.last_user_text(), 300),
            "output": _short(r.candidate.text, 300) or r.candidate.tool_calls,
        }
        for c, r in passing[:MAX_PASSING_EXAMPLES]
    ]
    constraints = {
        "prompt_kind": unit.kind,
        "variables_to_preserve": template_vars(current),
        "revisions_requested": n_revisions,
    }
    user = (
        f"<current_prompt>\n{current}\n</current_prompt>\n\n"
        f"<failures_json>\n{json.dumps(failures, ensure_ascii=False, default=str)}\n</failures_json>\n\n"
        f"<passing_examples>\n{json.dumps(examples, ensure_ascii=False, default=str)}\n</passing_examples>\n\n"
        f"<constraints>\n{json.dumps(constraints)}\n</constraints>"
    )
    return TestCase(
        prompt_id="__fixer__",
        messages=[
            Message(role="system", content=fixer_system_prompt()),
            Message(role="user", content=user),
        ],
    )


def parse_fixer_reply(text: str | None) -> tuple[str, list[dict[str, Any]]]:
    """Extract ``(diagnosis, revisions)`` from the fixer reply (empty on failure)."""
    if not text:
        return "", []
    m = _JSON_OBJ.search(text)
    if not m:
        return "", []
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return "", []
    revs = [
        r
        for r in data.get("revisions", [])
        if isinstance(r, dict) and isinstance(r.get("prompt"), str)
    ]
    return str(data.get("diagnosis", "")), revs


def valid_revision(original: str, revised: str) -> str | None:
    """Return a reason the revision is unusable, or None if it's acceptable."""
    if not revised.strip():
        return "empty prompt"
    if revised.strip() == original.strip():
        return "no change"
    missing = set(VAR_RE.findall(original)) - set(VAR_RE.findall(revised))
    if missing:
        return f"drops variable(s) {sorted(missing)}"
    return None


# --------------------------------------------------------------------------- validation
@dataclass
class Evaluation:
    """Outcome of replaying one prompt version on the fix and holdout sets."""

    fix_passed: set[str]
    holdout_passed: set[str]
    results: dict[str, CaseResult]

    def score(self, n_fix: int, n_hold: int) -> float:
        fix_rate = len(self.fix_passed) / n_fix if n_fix else 1.0
        hold_rate = len(self.holdout_passed) / n_hold if n_hold else 1.0
        return fix_rate + hold_rate


async def evaluate(
    ctx: Context,
    unit: PromptUnit,
    text: str,
    params: dict[str, Any],
    fix_cases: list[TestCase],
    holdout: list[TestCase],
    baselines: dict[str, Any],
    to_model: str,
) -> Evaluation:
    """Replay ``text`` on the candidate model for fix + holdout cases and classify them."""
    import asyncio

    from shiftwise.pipeline import compare_case

    comp_ctx = CompareContext(config=ctx.cfg, engine=ctx.engine, candidate_model=to_model)

    async def one(case: TestCase) -> CaseResult:
        revised = apply_revision(case, unit, text, params)
        out = await ctx.engine.call(to_model, revised)
        return await compare_case(case, baselines[case.id], [out], comp_ctx)

    all_cases = fix_cases + holdout
    results = await asyncio.gather(*(one(c) for c in all_cases))
    by_id = {r.case_id: r for r in results}
    return Evaluation(
        fix_passed={c.id for c in fix_cases if by_id[c.id].passed},
        holdout_passed={c.id for c in holdout if by_id[c.id].passed},
        results=by_id,
    )


# --------------------------------------------------------------------------- the loop
async def fix_prompt(
    ctx: Context,
    unit: PromptUnit,
    results: dict[str, CaseResult],
    to_model: str,
    console: Console | None = None,
) -> dict[str, Any]:
    """Run diagnose -> propose -> validate -> select for one prompt. Returns the fix record."""
    cfg = ctx.cfg
    fixer = cfg.models.fixer
    assert fixer is not None
    cases = unit.cases
    fix_cases, holdout = split_holdout(cases, cfg.fix.holdout_ratio, seed=cfg.fix.seed)
    if not fix_cases:  # tiny prompts: keep at least one case to learn from
        fix_cases, holdout = holdout[:1], holdout[1:]
    baselines = {c.id: results[c.id].baseline for c in cases}
    n_fix, n_hold = len(fix_cases), len(holdout)

    before = Evaluation(
        fix_passed={c.id for c in fix_cases if results[c.id].passed},
        holdout_passed={c.id for c in holdout if results[c.id].passed},
        results={c.id: results[c.id] for c in cases},
    )
    record: dict[str, Any] = {
        "prompt_id": unit.prompt_id,
        "kind": unit.kind,
        "is_template": unit.is_template,
        "source_path": unit.source_path,
        "original": unit.text,
        "revised": unit.text,
        "diff": "",
        "diagnosis": "",
        "rationale": "",
        "params": {},
        "iterations": 0,
        "fix_case_ids": [c.id for c in fix_cases],
        "holdout_case_ids": [c.id for c in holdout],
        "skipped_cases": unit.skipped,
        "before": {
            "fix_pass_rate": len(before.fix_passed) / n_fix if n_fix else 1.0,
            "holdout_pass_rate": len(before.holdout_passed) / n_hold if n_hold else 1.0,
        },
        "attempts": [],
        "stopped": "",
    }

    best, best_text = before, unit.text
    best_params: dict[str, Any] = {}
    best_score = before.score(n_fix, n_hold)
    for iteration in range(1, cfg.fix.max_iterations + 1):
        record["iterations"] = iteration
        failing = [(c, best.results[c.id]) for c in fix_cases if c.id not in best.fix_passed]
        passing = [(c, best.results[c.id]) for c in fix_cases if c.id in best.fix_passed]
        if not failing and len(best.holdout_passed) == n_hold:
            record["stopped"] = "all cases pass"
            break
        if not failing:
            # Learn from failing holdout cases only when the fix set is clean.
            failing = [(c, best.results[c.id]) for c in holdout if c.id not in best.holdout_passed]
        try:
            req = build_fixer_case(
                unit, best_text, failing, passing, cfg.fix.candidates_per_iteration
            )
            reply = await ctx.engine.call(fixer, req, {"temperature": cfg.fix.temperature})
            diagnosis, revisions = parse_fixer_reply(reply.text)
            if reply.error or not revisions:
                record["stopped"] = (
                    f"fixer returned no usable revisions ({reply.error or 'unparseable reply'})"
                )
                break
            if diagnosis:
                record["diagnosis"] = diagnosis
            improved = False
            for rev in revisions[: cfg.fix.candidates_per_iteration]:
                text, params = rev["prompt"], dict(rev.get("params") or {})
                reason = valid_revision(unit.text, text)
                attempt: dict[str, Any] = {
                    "iteration": iteration,
                    "rationale": rev.get("rationale", ""),
                    "rejected": reason,
                }
                if reason:
                    record["attempts"].append(attempt)
                    continue
                ev = await evaluate(
                    ctx,
                    unit,
                    text,
                    {**best_params, **params},
                    fix_cases,
                    holdout,
                    baselines,
                    to_model,
                )
                regressions = len(before.holdout_passed - ev.holdout_passed)
                score = ev.score(n_fix, n_hold)
                attempt.update(
                    fix_pass_rate=len(ev.fix_passed) / n_fix if n_fix else 1.0,
                    holdout_pass_rate=len(ev.holdout_passed) / n_hold if n_hold else 1.0,
                    holdout_regressions=regressions,
                )
                if regressions:
                    attempt["rejected"] = f"breaks {regressions} previously passing holdout case(s)"
                record["attempts"].append(attempt)
                if not regressions and score > best_score + 1e-9:
                    best, best_text, best_score = ev, text, score
                    best_params = {**best_params, **params}
                    record["rationale"] = rev.get("rationale", "")
                    improved = True
            if not improved:
                record["stopped"] = "no revision improved on the current prompt"
                break
        except BudgetExceededError as e:
            record["stopped"] = f"budget exhausted: {e}"
            break
    else:
        record["stopped"] = record["stopped"] or "max iterations reached"

    all_ids = {c.id for c in cases}
    passed_after = best.fix_passed | best.holdout_passed
    record.update(
        revised=best_text,
        params=best_params,
        diff=unified_diff(unit.text, best_text, unit.prompt_id) if best_text != unit.text else "",
        after={
            "fix_pass_rate": len(best.fix_passed) / n_fix if n_fix else 1.0,
            "holdout_pass_rate": len(best.holdout_passed) / n_hold if n_hold else 1.0,
            "holdout_regressions": len(before.holdout_passed - best.holdout_passed),
        },
        resolved=passed_after == all_ids,
        improved=best_text != unit.text,
        fixed_case_ids=sorted(passed_after - (before.fix_passed | before.holdout_passed)),
        applied=False,
    )
    if console is not None:
        status = (
            "resolved" if record["resolved"] else "improved" if record["improved"] else "not fixed"
        )
        console.print(f"  fix [bold]{unit.prompt_id}[/]: {status} ({record['stopped']})")
    return record


def write_fix_file(base: Path, run_id: str, fix: dict[str, Any]) -> Path:
    """Write ``.shiftwise/fixes/<prompt_id>.md`` with the diff, metrics and rationale."""
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", fix["prompt_id"])
    path = workspace_dir(base) / "fixes" / f"{safe}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    b, a = fix["before"], fix["after"]
    lines = [
        f"# Proposed fix: `{fix['prompt_id']}`",
        "",
        f"- Run: `{run_id}`",
        f"- Status: {'resolved' if fix['resolved'] else 'improved' if fix['improved'] else 'not fixed'}",
        f"- Fix set pass rate: {b['fix_pass_rate']:.0%} → {a['fix_pass_rate']:.0%}",
        f"- Holdout pass rate: {b['holdout_pass_rate']:.0%} → {a['holdout_pass_rate']:.0%} "
        f"({a['holdout_regressions']} regressions)",
        f"- Editing: {fix['kind']} prompt"
        + (f" in `{fix['source_path']}`" if fix.get("source_path") else ""),
        "",
        "## Diagnosis",
        "",
        fix.get("diagnosis") or "-",
        "",
        "## Change",
        "",
        fix.get("rationale") or "-",
        "",
        "```diff",
        fix.get("diff") or "(no change)",
        "```",
    ]
    if fix.get("params"):
        lines += [
            "",
            "## Suggested parameters",
            "",
            "```json",
            json.dumps(fix["params"], indent=2),
            "```",
        ]
    lines += ["", "## Proposed prompt", "", "```text", fix["revised"], "```", ""]
    lines.append(f"Apply with `shiftwise apply {run_id}` (asks before changing any file).")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


async def run_fixer(
    ctx: Context,
    run_id: str,
    cases: list[TestCase],
    results: list[CaseResult],
    to_model: str,
    console: Console | None = None,
) -> list[dict[str, Any]]:
    """Fix every prompt with medium-or-worse regressions. Marks fixed cases on ``results``."""
    cfg = ctx.cfg
    if not cfg.models.fixer:
        if console is not None:
            console.print("[yellow]Auto-fix skipped: set models.fixer in shiftwise.yaml.[/]")
        return []
    by_id = {r.case_id: r for r in results}
    broken = sorted(
        {
            r.prompt_id
            for r in results
            if SEVERITY_ORDER[r.severity] >= SEVERITY_ORDER["medium"]
            and "ERROR" not in r.regression_types
        }
    )
    if not broken:
        return []
    if console is not None:
        console.print(f"Auto-fixing {len(broken)} prompt(s) with {cfg.models.fixer}...")
    fixes = []
    for pid in broken:
        pcases = [c for c in cases if c.prompt_id == pid and c.id in by_id]
        unit = prompt_unit(pid, pcases, cfg.prompt_config(pid).source)
        fix = await fix_prompt(ctx, unit, by_id, to_model, console)
        if fix["improved"] and fix["after"]["holdout_regressions"] == 0:
            for cid in fix["fixed_case_ids"]:
                by_id[cid].fixed = True
        fix["fix_file"] = str(write_fix_file(cfg.base_dir, run_id, fix))
        ctx.db.save_fix(run_id, pid, fix)
        fixes.append(fix)
    return fixes
