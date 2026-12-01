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
from shiftwise.core.models import ModelOutput, TestCase
from shiftwise.core.replay import estimate_cost
from shiftwise.pipeline import Context, build_context, replay_and_store
from shiftwise.providers.base import MissingAPIKeyError, ProviderError
from shiftwise.storage.db import new_run_id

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
    console.print(f"Stored outputs for run {run_id}. Spent ${ctx.budget.spent_usd:.4f}.")
    return EXIT_OK
