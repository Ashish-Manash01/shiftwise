"""The `shiftwise run` flow: estimate -> confirm -> replay -> compare -> classify -> fix -> report."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

import typer
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn

from shiftwise.config import Config
from shiftwise.core.budget import BudgetExceededError
from shiftwise.core.classifier import summarize
from shiftwise.core.models import CaseResult, ModelOutput, RunSummary, TestCase
from shiftwise.core.replay import estimate_cost
from shiftwise.pipeline import Context, build_context, compare_all, replay_and_store
from shiftwise.providers.base import MissingAPIKeyError, ProviderError
from shiftwise.storage.db import new_run_id, utcnow_iso

EXIT_OK, EXIT_NO_GO, EXIT_USAGE, EXIT_BUDGET = 0, 1, 2, 3


def _confirm_budget(
    ctx: Context,
    cases: list[TestCase],
    frm: str | None,
    to: str,
    repeats: int,
    yes: bool,
    console: Console,
    print_estimate: Callable[[Any], None],
) -> bool:
    """Show the estimate; ask for confirmation if it exceeds the budget. False = abort."""
    cfg = ctx.cfg
    est = estimate_cost(
        cases,
        frm,
        [to],
        ctx.pricing,
        repeats=repeats,
        judge_model=cfg.models.judge,
        use_judge=any("llm_judge" in cfg.comparators_for(p) for p in {c.prompt_id for c in cases}),
    )
    cap = cfg.budget.max_budget_usd
    if cap is not None and est.total_usd > cap:
        print_estimate(est)
        if yes:
            console.print(
                f"[yellow]Estimate exceeds budget ${cap:.2f}; continuing because of --yes.[/]"
            )
            return True
        return typer.confirm(
            f"Estimated ${est.total_usd:.2f} exceeds the ${cap:.2f} budget. Continue?",
            default=False,
        )
    console.print(
        f"Estimated cost: ${est.total_usd:.4f}"
        + (" (some models unpriced)" if est.unknown_models else "")
    )
    return True


def execute_run(
    cfg: Config,
    cases: list[TestCase],
    frm: str | None,
    to: str,
    *,
    repeats: int = 1,
    use_cache: bool = True,
    fix: bool = False,
    yes: bool = False,
    open_report: bool = False,
    console: Console | None = None,
    print_estimate: Callable[[Any], None] = lambda e: None,
    ctx: Context | None = None,
) -> int:
    """Run the full migration check and return the process exit code."""
    console = console or Console()
    ctx = ctx or build_context(cfg, use_cache=use_cache)
    if not _confirm_budget(ctx, cases, frm, to, repeats, yes, console, print_estimate):
        console.print("Aborted: nothing was sent.")
        return EXIT_BUDGET

    run_id = new_run_id()
    ctx.db.create_run(run_id, frm, to, meta={"repeats": repeats, "cases": len(cases)})
    console.print(
        f"Run [bold]{run_id}[/]: {len(cases)} case(s), {frm or 'logged baselines'} -> {to}"
    )
    try:
        code = asyncio.run(
            _run_async(ctx, run_id, cases, frm, to, repeats, use_cache, fix, console)
        )
    except BudgetExceededError as e:
        ctx.db.update_run(run_id, status="budget_exceeded")
        console.print(f"[bold red]Budget exceeded:[/] {e}")
        return EXIT_BUDGET
    except (MissingAPIKeyError, ProviderError) as e:
        ctx.db.update_run(run_id, status="failed")
        console.print(f"[bold red]Error:[/] {e}")
        return EXIT_USAGE
    if open_report and code in (EXIT_OK, EXIT_NO_GO):
        import webbrowser

        from shiftwise.report import report_dir

        webbrowser.open((report_dir(cfg.base_dir, run_id) / "report.html").as_uri())
    return code


async def _run_async(
    ctx: Context,
    run_id: str,
    cases: list[TestCase],
    frm: str | None,
    to: str,
    repeats: int,
    use_cache: bool,
    fix: bool,
    console: Console,
) -> int:
    needs_baseline = sum(1 for c in cases if c.baseline_output is None) if frm else 0
    total = needs_baseline + len(cases) * repeats
    counts = {"ok": 0, "err": 0}
    with Progress(
        TextColumn("[bold]Replaying"),
        BarColumn(),
        MofNCompleteColumn(),
        TextColumn("[green]{task.fields[ok]} ok[/] [red]{task.fields[err]} errors[/]"),
        TimeElapsedColumn(),
        console=console,
        transient=False,
    ) as progress:
        task = progress.add_task("replay", total=total, ok=0, err=0)

        def on_output(role: str, model: str, out: ModelOutput) -> None:
            if role == "baseline" and out.source == "log":
                return
            counts["err" if out.error else "ok"] += 1
            progress.update(task, advance=1, ok=counts["ok"], err=counts["err"])

        result = await replay_and_store(
            ctx, run_id, cases, frm, [to], repeats=repeats, use_cache=use_cache, on_output=on_output
        )
    for note in result.notes:
        console.print(f"[dim]note:[/] {note}")
    ctx.db.update_run(run_id, status="replayed")

    tally = {"pass": 0, "fail": 0}
    with Progress(
        TextColumn("[bold]Comparing"),
        BarColumn(),
        MofNCompleteColumn(),
        TextColumn("[green]{task.fields[passed]} pass[/] [red]{task.fields[failed]} fail[/]"),
        console=console,
    ) as progress:
        task = progress.add_task("compare", total=len(cases), passed=0, failed=0)

        def on_result(r: CaseResult) -> None:
            tally["pass" if r.passed else "fail"] += 1
            progress.update(task, advance=1, passed=tally["pass"], failed=tally["fail"])

        results = await compare_all(
            ctx, cases, result.baselines, result.candidates[to], to, on_result=on_result
        )
    ctx.db.save_results(run_id, to, results)

    fixes: list[dict[str, Any]] = []
    if fix:
        from shiftwise.agents.fixer import run_fixer

        fixes = await run_fixer(ctx, run_id, cases, results, to, console=console)

    summary = finalize(ctx, run_id, frm or "logs", to, results, cases, fixes, notes=result.notes)
    print_summary(summary, console, ctx.cfg.base_dir)
    return EXIT_NO_GO if summary.verdict == "NO_GO" else EXIT_OK


def finalize(
    ctx: Context,
    run_id: str,
    frm: str,
    to: str,
    results: list[CaseResult],
    cases: list[TestCase],
    fixes: list[dict[str, Any]],
    notes: list[str] | None = None,
) -> RunSummary:
    """Summarize, decide the verdict, persist and write all reports."""
    cfg = ctx.cfg
    all_notes = list(notes or [])
    if ctx.budget.unknown_cost_calls:
        all_notes.append(
            f"{ctx.budget.unknown_cost_calls} call(s) used models with no price entry; their cost is unknown."
        )
    dropped = sorted({p for r in results for p in r.notes.get("sampling_params_dropped", [])})
    if dropped:
        all_notes.append(
            f"The candidate API dropped sampling params ({', '.join(dropped)}); quality drops on "
            "those cases were downgraded one severity level."
        )
    mismatched = sorted(
        {str(r.notes["model_mismatch"]) for r in results if r.notes.get("model_mismatch")}
    )
    if mismatched:
        all_notes.append(
            "Provider answered with a different model version: "
            + ", ".join(mismatched)
            + " (possible silent re-routing)."
        )
    from shiftwise.providers.pricing import tokenizer_factor

    if tokenizer_factor(to) > tokenizer_factor(frm):
        all_notes.append(
            f"{to} uses a newer Anthropic tokenizer that produces ~30% more tokens for the same text: "
            "a hidden cost of this migration."
        )
    summary = summarize(
        run_id,
        frm,
        to,
        results,
        go_threshold=cfg.verdict.go_threshold,
        notes=all_notes,
        created_at=utcnow_iso(),
    )
    ctx.db.save_results(run_id, to, results)
    ctx.db.update_run(run_id, status="done", summary=summary)
    from shiftwise.report import ReportData, write_reports

    write_reports(cfg.base_dir, ReportData(summary, results, {c.id: c for c in cases}, fixes))
    return summary


VERDICT_STYLE = {"GO": "bold green", "GO_WITH_FIXES": "bold yellow", "NO_GO": "bold red"}


def print_summary(summary: RunSummary, console: Console, base: Any) -> None:
    """Print the verdict, key numbers and per-prompt table."""
    from rich.table import Table

    from shiftwise.report import pct_delta, report_dir

    s = summary
    console.print()
    console.print(
        f"Verdict: [{VERDICT_STYLE[s.verdict]}]{s.verdict}[/]   pass rate {s.pass_rate:.0%} of {s.total_cases} cases"
    )
    cd = pct_delta(s.cost_candidate_usd, s.cost_baseline_usd)
    console.print(
        f"Cost ${s.cost_baseline_usd:.4f} -> ${s.cost_candidate_usd:.4f}"
        + (f" ({cd:+.0%})" if cd is not None else "")
        + f"   latency p50 {s.latency_p50_ms['baseline']:.0f} -> {s.latency_p50_ms['candidate']:.0f} ms"
    )
    table = Table(show_edge=False)
    for col in ("prompt", "cases", "pass", "worst", "regressions", "auto-fix"):
        table.add_column(col)
    for pid, p in s.by_prompt.items():
        types = ", ".join(f"{k} x{v}" for k, v in p["regression_types"].items())
        fixed = "[green]fixed[/]" if p.get("fixed") else ""
        table.add_row(
            pid, str(p["total"]), f"{p['pass_rate']:.0%}", p["worst_severity"], types or "-", fixed
        )
    console.print(table)
    out = report_dir(base, s.run_id)
    console.print(f"Reports: {out / 'report.html'}", soft_wrap=True)
    console.print(f"         {out / 'report.md'}", soft_wrap=True)
