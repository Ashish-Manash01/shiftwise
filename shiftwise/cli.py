"""Shiftwise command-line interface."""

from __future__ import annotations

import contextlib
import logging
import sys
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

from shiftwise import __version__
from shiftwise.config import DEFAULT_CONFIG_NAME, Config, ConfigError, load_config
from shiftwise.storage.db import Database

# Exit codes (Section 7).
EXIT_OK = 0
EXIT_NO_GO = 1
EXIT_USAGE = 2
EXIT_BUDGET = 3

app = typer.Typer(
    name="shiftwise",
    help="Switch LLMs safely. Replay, compare, auto-fix, ship.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
cache_app = typer.Typer(help="Manage the response cache.", no_args_is_help=True)
app.add_typer(cache_app, name="cache")

console = Console()
err_console = Console(stderr=True)

ConfigOpt = Annotated[
    Path | None, typer.Option("--config", "-c", help="Path to shiftwise.yaml.", show_default=False)
]
VerboseOpt = Annotated[bool, typer.Option("--verbose", "-v", help="Verbose (DEBUG) logging.")]


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.WARNING,
        format="%(message)s",
        handlers=[RichHandler(console=err_console, show_path=False, show_time=False)],
        force=True,
    )
    # Keep SDK/http chatter out of the logs; it can include request bodies at DEBUG.
    for noisy in ("httpx", "httpcore", "openai", "anthropic", "google_genai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _fail(message: str, code: int = EXIT_USAGE) -> typer.Exit:
    err_console.print(f"[bold red]Error:[/] {message}")
    return typer.Exit(code)


def _load(config: Path | None, verbose: bool, required: bool = False) -> Config:
    _setup_logging(verbose)
    try:
        return load_config(config, required=required)
    except ConfigError as e:
        raise _fail(str(e)) from e


def _project_base(cfg: Config) -> Path:
    return cfg.base_dir


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"shiftwise {__version__}")
        raise typer.Exit()


@app.callback()
def _root(
    version: Annotated[
        bool | None,
        typer.Option(
            "--version", callback=_version_callback, is_eager=True, help="Show version and exit."
        ),
    ] = None,
) -> None:
    """Switch LLMs safely. Replay, compare, auto-fix, ship."""


# --------------------------------------------------------------------------- init
@app.command()
def init(
    directory: Annotated[Path, typer.Argument(help="Project directory.")] = Path("."),
    demo: Annotated[
        bool, typer.Option("--demo", help="Use MockProvider so everything runs offline.")
    ] = False,
    yes: Annotated[
        bool, typer.Option("--yes", "-y", help="Accept defaults without prompting.")
    ] = False,
    force: Annotated[
        bool, typer.Option("--force", help="Overwrite an existing shiftwise.yaml.")
    ] = False,
    config: ConfigOpt = None,
    verbose: VerboseOpt = False,
) -> None:
    """Create shiftwise.yaml and example cases."""
    from shiftwise.scaffold import ensure_gitignore, render_config, write_example_cases

    _setup_logging(verbose)
    directory.mkdir(parents=True, exist_ok=True)
    cfg_path = config or directory / DEFAULT_CONFIG_NAME
    if cfg_path.exists() and not force:
        raise _fail(f"{cfg_path} already exists. Use --force to overwrite it.")

    if demo:
        defaults = ["mock/gold", "mock/candidate", "mock/judge", "mock/fixer", "mock/hash-embed"]
    else:
        defaults = [
            "openai/gpt-5",
            "openai/gpt-6.1-sol",
            "anthropic/claude-sonnet-5-5",
            "anthropic/claude-opus-5-5",
            "openai/text-embedding-3-small",
        ]
    project = directory.resolve().name or "my-app"
    if not yes and sys.stdin.isatty():
        project = typer.prompt("Project name", default=project)
        defaults[0] = typer.prompt("Current model (from)", default=defaults[0])
        defaults[1] = typer.prompt("Candidate model (to)", default=defaults[1])
        defaults[2] = typer.prompt("Judge model", default=defaults[2])
    frm, to, judge, fixer, emb = defaults
    cfg_path.write_text(
        render_config(project, frm, to, judge, fixer, emb, demo=demo), encoding="utf-8"
    )

    cases_path = directory / "cases.jsonl"
    if not cases_path.exists():
        write_example_cases(cases_path)
    changed = ensure_gitignore(directory)

    console.print(f"[green]Created[/] {cfg_path}", soft_wrap=True)
    console.print(f"[green]Created[/] {cases_path}" if cases_path.exists() else "", soft_wrap=True)
    if changed:
        console.print("[green]Added[/] .shiftwise/ to .gitignore")
    console.print("\nNext: [bold]shiftwise estimate[/] then [bold]shiftwise run[/]")


# --------------------------------------------------------------------------- runs
@app.command()
def runs(
    limit: Annotated[int, typer.Option(help="Max runs to show.")] = 20,
    config: ConfigOpt = None,
    verbose: VerboseOpt = False,
) -> None:
    """List previous runs."""
    cfg = _load(config, verbose)
    db = Database.for_project(_project_base(cfg))
    rows = db.list_runs(limit)
    if not rows:
        console.print("No runs yet. Try [bold]shiftwise run[/].")
        return
    table = Table(title="Shiftwise runs")
    table.add_column("run id (UTC time)", no_wrap=True)  # never truncate: users copy it
    table.add_column("kind")
    table.add_column("models", overflow="fold")
    table.add_column("status")
    table.add_column("pass", justify="right")
    table.add_column("verdict", no_wrap=True)
    for r in rows:
        s = r.get("summary") or {}
        pr = s.get("pass_rate")
        frm, to = r["from_model"] or "logs", r["to_model"] or ""
        if r["kind"] == "optimize":
            models = f"{frm} vs {len(to.split(','))} candidate(s)"
        else:
            models = f"{frm} -> {to}"
        table.add_row(
            r["run_id"],
            r["kind"],
            models,
            r["status"],
            f"{pr:.0%}" if isinstance(pr, (int, float)) else "",
            s.get("verdict", ""),
        )
    console.print(table)


# --------------------------------------------------------------------------- helpers
def _resolve_models(
    cfg: Config, from_model: str | None, to_model: str | None
) -> tuple[str | None, str]:
    frm = from_model or cfg.models.from_
    to = to_model or cfg.models.to
    if not to:
        raise _fail(
            "No candidate model. Pass --to provider/model or set models.to in shiftwise.yaml."
        )
    return frm, to


def _load_cases_or_fail(
    cfg: Config, cases: Path | None, fmt: str | None, sample: int | None
) -> list:  # type: ignore[type-arg]
    from shiftwise.ingest.base import IngestError
    from shiftwise.pipeline import load_run_cases

    try:
        loaded = load_run_cases(cfg, cases, fmt, sample)
    except (IngestError, ConfigError) as e:
        raise _fail(str(e)) from e
    if not loaded:
        raise _fail("No test cases found in the input.")
    return loaded


def _print_estimate(est: object) -> None:
    from shiftwise.core.replay import Estimate

    assert isinstance(est, Estimate)
    table = Table(title="Cost estimate (approximate, no API calls made)")
    for col in ("role", "model", "calls", "input tok", "output tok", "est. cost"):
        table.add_column(col, justify="right" if col not in ("role", "model") else "left")
    for r in est.rows:
        model = r.model + (
            f" (x{r.tokenizer_factor} tokenizer)" if r.tokenizer_factor != 1.0 else ""
        )
        cost = "unknown" if r.cost_usd is None else f"${r.cost_usd:.4f}"
        table.add_row(
            r.role, model, str(r.calls), f"{r.input_tokens:,}", f"{r.output_tokens:,}", cost
        )
    console.print(table)
    console.print(f"Estimated total: [bold]${est.total_usd:.4f}[/]")
    if est.unknown_models:
        console.print(
            f"[yellow]No price for {', '.join(est.unknown_models)}: cost unknown (add it under `pricing:`).[/]"
        )


# --------------------------------------------------------------------------- ingest
@app.command("ingest")
def ingest_cmd(
    source: Annotated[Path, typer.Argument(help="Log file, CSV or prompts directory.")],
    fmt: Annotated[
        str | None,
        typer.Option(
            "--format", "-f", help="jsonl | openai_chat | csv | langfuse | helicone | prompts_dir"
        ),
    ] = None,
    sample: Annotated[
        int | None, typer.Option(help="Stratified sample size (by prompt_id).")
    ] = None,
    out: Annotated[Path, typer.Option("--out", "-o", help="Output JSONL path.")] = Path(
        "cases.jsonl"
    ),
    redact: Annotated[bool, typer.Option("--redact", help="Scrub PII before writing.")] = False,
    config: ConfigOpt = None,
    verbose: VerboseOpt = False,
) -> None:
    """Normalize logs or test files into native cases.jsonl."""
    from collections import Counter

    from shiftwise.ingest.base import IngestError, detect_format, ingest, write_jsonl

    cfg = _load(config, verbose)
    try:
        detected = fmt or detect_format(source) if source.exists() else fmt
        cases = ingest(source, fmt, sample=sample, seed=cfg.data.seed, config=cfg)
    except IngestError as e:
        raise _fail(str(e)) from e
    if redact or cfg.privacy.redact:
        cases = _redact(cfg, cases)
    write_jsonl(cases, out)
    with_baseline = sum(1 for c in cases if c.baseline_output is not None)
    by_prompt = Counter(c.prompt_id for c in cases)
    console.print(f"Read [bold]{len(cases)}[/] case(s) as {detected} from {source}")
    console.print(
        f"  {len(by_prompt)} prompt(s): "
        + ", ".join(f"{k} ({v})" for k, v in by_prompt.most_common(10))
    )
    console.print(f"  {with_baseline} case(s) include a logged baseline output")
    console.print(f"[green]Wrote[/] {out}", soft_wrap=True)


def _redact(cfg: Config, cases: list) -> list:  # type: ignore[type-arg]
    from shiftwise.privacy.redactor import Redactor

    red = Redactor(cfg.privacy.custom_patterns)
    cases = red.redact_cases(cases)
    summary = red.summary()
    if summary:
        console.print("Redacted: " + ", ".join(f"{k}={v}" for k, v in sorted(summary.items())))
    else:
        console.print("Redaction on: nothing matched.")
    return cases


# --------------------------------------------------------------------------- estimate
@app.command()
def estimate(
    from_model: Annotated[
        str | None, typer.Option("--from", help="Current model (provider/model).")
    ] = None,
    to_model: Annotated[
        str | None, typer.Option("--to", help="Candidate model (provider/model).")
    ] = None,
    cases: Annotated[Path | None, typer.Option(help="Cases file (default: data.source).")] = None,
    fmt: Annotated[str | None, typer.Option("--format", "-f", help="Input format.")] = None,
    sample: Annotated[int | None, typer.Option(help="Stratified sample size.")] = None,
    repeats: Annotated[int | None, typer.Option(help="Runs per case.")] = None,
    config: ConfigOpt = None,
    verbose: VerboseOpt = False,
) -> None:
    """Estimate the cost of a run without calling any API."""
    from shiftwise.core.replay import estimate_cost
    from shiftwise.providers.pricing import PricingTable

    cfg = _load(config, verbose)
    frm, to = _resolve_models(cfg, from_model, to_model)
    loaded = _load_cases_or_fail(cfg, cases, fmt, sample)
    est = estimate_cost(
        loaded,
        frm,
        [to],
        PricingTable(cfg.pricing),
        repeats=repeats or cfg.replay.repeats,
        judge_model=cfg.models.judge,
        use_judge=any("llm_judge" in cfg.comparators_for(p) for p in {c.prompt_id for c in loaded}),
    )
    console.print(f"{len(loaded)} case(s), {frm or 'logged baselines'} -> {to}")
    _print_estimate(est)


# --------------------------------------------------------------------------- run
@app.command()
def run(
    from_model: Annotated[
        str | None, typer.Option("--from", help="Current model (provider/model).")
    ] = None,
    to_model: Annotated[
        str | None, typer.Option("--to", help="Candidate model (provider/model).")
    ] = None,
    cases: Annotated[Path | None, typer.Option(help="Cases file (default: data.source).")] = None,
    fmt: Annotated[str | None, typer.Option("--format", "-f", help="Input format.")] = None,
    sample: Annotated[int | None, typer.Option(help="Stratified sample size.")] = None,
    repeats: Annotated[
        int | None, typer.Option(help="Run each case K times to measure noise.")
    ] = None,
    fix: Annotated[
        bool, typer.Option("--fix", help="Run the auto-fix agent on regressions.")
    ] = False,
    redact: Annotated[
        bool, typer.Option("--redact", help="Scrub PII before sending anything.")
    ] = False,
    no_cache: Annotated[
        bool, typer.Option("--no-cache", help="Bypass the response cache.")
    ] = False,
    budget: Annotated[float | None, typer.Option(help="Override budget.max_budget_usd.")] = None,
    yes: Annotated[
        bool, typer.Option("--yes", "-y", help="Don't ask for budget confirmation.")
    ] = False,
    open_report: Annotated[
        bool, typer.Option("--open", help="Open the HTML report when done.")
    ] = False,
    config: ConfigOpt = None,
    verbose: VerboseOpt = False,
) -> None:
    """Replay cases on the old and new model, compare, classify and report."""
    from shiftwise.runner import execute_run

    cfg = _load(config, verbose)
    if budget is not None:
        cfg.budget.max_budget_usd = budget
    frm, to = _resolve_models(cfg, from_model, to_model)
    loaded = _load_cases_or_fail(cfg, cases, fmt, sample)
    if redact or cfg.privacy.redact:
        loaded = _redact(cfg, loaded)
    code = execute_run(
        cfg,
        loaded,
        frm,
        to,
        repeats=repeats or cfg.replay.repeats,
        use_cache=not no_cache,
        fix=fix or cfg.fix.enabled,
        yes=yes,
        open_report=open_report,
        console=console,
        print_estimate=_print_estimate,
    )
    raise typer.Exit(code)


# --------------------------------------------------------------------------- report
def _resolve_run(db: Database, ref: str) -> str:
    run_id = db.resolve_run_id(ref)
    if run_id is None:
        raise _fail(f"No unique run matches '{ref}'. See `shiftwise runs`.")
    return run_id


@app.command()
def report(
    run_id: Annotated[str, typer.Argument(help="Run id, unique prefix, or 'latest'.")] = "latest",
    fmt: Annotated[str, typer.Option("--format", "-f", help="html | md | json | all")] = "all",
    open_report: Annotated[
        bool, typer.Option("--open", help="Open the HTML report in a browser.")
    ] = False,
    config: ConfigOpt = None,
    verbose: VerboseOpt = False,
) -> None:
    """Regenerate the report for a previous run."""
    from shiftwise.core.models import RunSummary
    from shiftwise.report import FORMATS, ReportData, write_reports

    cfg = _load(config, verbose)
    db = Database.for_project(cfg.base_dir)
    rid = _resolve_run(db, run_id)
    run_row = db.get_run(rid)
    assert run_row is not None
    if not run_row.get("summary"):
        raise _fail(f"Run {rid} has no results yet (status: {run_row['status']}).")
    if fmt != "all" and fmt not in FORMATS:
        raise _fail(f"--format must be one of {', '.join(FORMATS)} or all")
    summary = RunSummary.model_validate(run_row["summary"])
    meta = run_row.get("meta") or {}
    data = ReportData(
        summary,
        db.load_results(rid, summary.to_model)
        if run_row["kind"] == "run"
        else db.load_results(rid),
        {c.id: c for c in db.load_cases(rid)},
        db.load_fixes(rid),
        meta.get("optimize"),
    )
    paths = write_reports(cfg.base_dir, data, FORMATS if fmt == "all" else (fmt,))
    for p in paths.values():
        console.print(f"[green]Wrote[/] {p}", soft_wrap=True)
    if fmt in ("md",):
        console.print(paths["md"].read_text(encoding="utf-8"), markup=False, highlight=False)
    if open_report and "html" in paths:
        import webbrowser

        webbrowser.open(paths["html"].as_uri())


# --------------------------------------------------------------------------- fix / apply
@app.command()
def fix(
    run_id: Annotated[str, typer.Argument(help="Run id, unique prefix, or 'latest'.")] = "latest",
    budget: Annotated[float | None, typer.Option(help="Override budget.max_budget_usd.")] = None,
    config: ConfigOpt = None,
    verbose: VerboseOpt = False,
) -> None:
    """Run the auto-fix agent on an existing run's regressions."""
    import asyncio

    from shiftwise.agents.fixer import run_fixer
    from shiftwise.core.budget import BudgetExceededError
    from shiftwise.pipeline import build_context
    from shiftwise.providers.base import MissingAPIKeyError, ProviderError
    from shiftwise.runner import finalize, print_summary

    cfg = _load(config, verbose)
    if budget is not None:
        cfg.budget.max_budget_usd = budget
    ctx = build_context(cfg)
    rid = _resolve_run(ctx.db, run_id)
    row = ctx.db.get_run(rid)
    assert row is not None
    if row["kind"] != "run" or not row.get("summary"):
        raise _fail(f"Run {rid} has no comparison results to fix.")
    to = row["to_model"]
    cases = ctx.db.load_cases(rid)
    results = ctx.db.load_results(rid, to)
    try:
        fixes = asyncio.run(run_fixer(ctx, rid, cases, results, to, console=console))
    except BudgetExceededError as e:
        raise _fail(str(e), EXIT_BUDGET) from e
    except (MissingAPIKeyError, ProviderError) as e:
        raise _fail(str(e)) from e
    if not fixes:
        console.print(
            "Nothing to fix: no medium-or-worse regressions (or no fixer model configured)."
        )
    summary = finalize(
        ctx,
        rid,
        row["from_model"] or "logs",
        to,
        results,
        cases,
        fixes,
        notes=row["summary"].get("notes"),
    )
    print_summary(summary, console, cfg.base_dir)
    for f in fixes:
        console.print(f"Fix proposal: {f['fix_file']}", soft_wrap=True)
    raise typer.Exit(EXIT_NO_GO if summary.verdict == "NO_GO" else EXIT_OK)


@app.command()
def apply(
    run_id: Annotated[str, typer.Argument(help="Run id, unique prefix, or 'latest'.")] = "latest",
    yes: Annotated[
        bool, typer.Option("--yes", "-y", help="Apply every valid fix without asking.")
    ] = False,
    config: ConfigOpt = None,
    verbose: VerboseOpt = False,
) -> None:
    """Review proposed prompt fixes and apply the ones you accept."""
    from rich.syntax import Syntax

    from shiftwise.agents.apply import ApplyError, plan_apply, write_plan

    cfg = _load(config, verbose)
    db = Database.for_project(cfg.base_dir)
    rid = _resolve_run(db, run_id)
    fixes = db.load_fixes(rid)
    if not fixes:
        raise _fail(f"Run {rid} has no proposed fixes. Run `shiftwise fix {rid}` first.")
    applied = 0
    for f in fixes:
        console.rule(f"[bold]{f['prompt_id']}")
        if f.get("applied"):
            console.print("Already applied.")
            continue
        try:
            plan = plan_apply(cfg.base_dir, f)
        except ApplyError as e:
            console.print(f"[yellow]Can't apply automatically:[/] {e}")
            if f.get("improved"):
                console.print(f"Proposed prompt saved in {f.get('fix_file')}", soft_wrap=True)
            continue
        if f.get("diff"):
            console.print(Syntax(f["diff"], "diff", theme="ansi_dark", word_wrap=True))
        b, a = f["before"], f["after"]
        console.print(
            f"fix set {b['fix_pass_rate']:.0%} -> {a['fix_pass_rate']:.0%}, "
            f"holdout {b['holdout_pass_rate']:.0%} -> {a['holdout_pass_rate']:.0%}"
        )
        if f.get("params"):
            console.print(f"[dim]Also suggested (apply in code): params {f['params']}[/]")
        if yes or typer.confirm(f"Write this change to {plan.path}?", default=False):
            write_plan(plan)
            f["applied"] = True
            db.save_fix(rid, f["prompt_id"], f)
            applied += 1
            console.print(f"[green]Updated[/] {plan.path}", soft_wrap=True)
        else:
            console.print("Skipped.")
    console.print(f"\nApplied {applied} of {len(fixes)} fix(es).")


# --------------------------------------------------------------------------- optimize
@app.command()
def optimize(
    baseline: Annotated[
        str | None,
        typer.Option(help="Reference model (default: optimize.baseline or models.from)."),
    ] = None,
    candidates: Annotated[
        str | None, typer.Option(help="Comma-separated candidate models.")
    ] = None,
    cases: Annotated[Path | None, typer.Option(help="Cases file (default: data.source).")] = None,
    fmt: Annotated[str | None, typer.Option("--format", "-f", help="Input format.")] = None,
    sample: Annotated[int | None, typer.Option(help="Stratified sample size.")] = None,
    no_cache: Annotated[
        bool, typer.Option("--no-cache", help="Bypass the response cache.")
    ] = False,
    budget: Annotated[float | None, typer.Option(help="Override budget.max_budget_usd.")] = None,
    yes: Annotated[
        bool, typer.Option("--yes", "-y", help="Don't ask for budget confirmation.")
    ] = False,
    open_report: Annotated[
        bool, typer.Option("--open", help="Open the HTML report when done.")
    ] = False,
    config: ConfigOpt = None,
    verbose: VerboseOpt = False,
) -> None:
    """Rank candidate models by quality vs cost and recommend per-prompt routing."""
    import asyncio

    from shiftwise.core.budget import BudgetExceededError
    from shiftwise.core.replay import estimate_cost
    from shiftwise.optimize.optimizer import best_candidate, run_optimize
    from shiftwise.pipeline import build_context
    from shiftwise.providers.base import MissingAPIKeyError, ProviderError
    from shiftwise.report import ReportData, report_dir, write_reports
    from shiftwise.runner import finalize
    from shiftwise.storage.db import new_run_id

    cfg = _load(config, verbose)
    if budget is not None:
        cfg.budget.max_budget_usd = budget
    base = baseline or cfg.optimize.baseline or cfg.models.from_
    cands = (
        [c.strip() for c in candidates.split(",") if c.strip()]
        if candidates
        else list(cfg.optimize.candidates)
    )
    if not base:
        raise _fail("No baseline model. Pass --baseline or set models.from in shiftwise.yaml.")
    if not cands:
        raise _fail(
            "No candidates. Pass --candidates a,b,c or set optimize.candidates in shiftwise.yaml."
        )
    loaded = _load_cases_or_fail(cfg, cases, fmt, sample)
    if cfg.privacy.redact:
        loaded = _redact(cfg, loaded)
    ctx = build_context(cfg, use_cache=not no_cache)
    est = estimate_cost(
        loaded,
        base,
        cands,
        ctx.pricing,
        judge_model=cfg.models.judge,
        use_judge=any("llm_judge" in cfg.comparators_for(p) for p in {c.prompt_id for c in loaded}),
    )
    cap = cfg.budget.max_budget_usd
    _print_estimate(est)
    if (
        cap is not None
        and est.total_usd > cap
        and not yes
        and not typer.confirm(
            f"Estimated ${est.total_usd:.2f} exceeds the ${cap:.2f} budget. Continue?",
            default=False,
        )
    ):
        console.print("Aborted: nothing was sent.")
        raise typer.Exit(EXIT_BUDGET)

    run_id = new_run_id()
    ctx.db.create_run(run_id, base, ",".join(cands), kind="optimize")
    console.print(
        f"Optimize run [bold]{run_id}[/]: {len(loaded)} case(s), baseline {base}, {len(cands)} candidate(s)"
    )
    try:
        data, results_by_model = asyncio.run(
            run_optimize(ctx, run_id, loaded, base, cands, use_cache=not no_cache)
        )
    except BudgetExceededError as e:
        ctx.db.update_run(run_id, status="budget_exceeded")
        raise _fail(str(e), EXIT_BUDGET) from e
    except (MissingAPIKeyError, ProviderError) as e:
        ctx.db.update_run(run_id, status="failed")
        raise _fail(str(e)) from e

    table = Table(title=f"Quality vs cost (baseline {base})")
    for col in (
        "model",
        "quality",
        "pass rate",
        "judge",
        "cost",
        "vs baseline",
        "p50 ms",
        "pareto",
    ):
        table.add_column(col, justify="left" if col == "model" else "right")
    for r in data["rows"]:
        table.add_row(
            r["model"] + (" (baseline)" if r["is_baseline"] else ""),
            f"{r['quality']:.0%}",
            f"{r['pass_rate']:.0%}",
            "n/a" if r["judge_mean"] is None else f"{r['judge_mean']:.2f}",
            "unknown" if r["cost_usd"] is None else f"${r['cost_usd']:.4f}",
            "n/a" if r["cost_ratio"] is None else f"{r['cost_ratio']:.0%}",
            f"{r['latency_p50_ms']:.0f}",
            "*" if r["pareto"] else "",
        )
    console.print(table)
    for h in data["headlines"]:
        console.print(f"  - {h}")
    console.print("\n[bold]Per-prompt routing[/]")
    for p in data["per_prompt"]:
        sav = f" (saves ${p['monthly_savings_usd']:,.2f}/month)" if p["monthly_savings_usd"] else ""
        console.print(f"  {p['prompt_id']}: {p['reason']}{sav}")
    if data["monthly_savings_usd"] is not None:
        console.print(
            f"Projected monthly savings with routing: [bold]${data['monthly_savings_usd']:,.2f}[/]"
        )

    best = best_candidate(data)
    best_results = results_by_model[best]
    summary = finalize(ctx, run_id, base, best, best_results, loaded, [], notes=data["notes"])
    ctx.db.update_run(run_id, meta={"optimize": data, "candidates": cands})
    write_reports(
        cfg.base_dir, ReportData(summary, best_results, {c.id: c for c in loaded}, [], data)
    )
    html = report_dir(cfg.base_dir, run_id) / "report.html"
    console.print(f"Report (detail for best candidate {best}): {html}", soft_wrap=True)
    if open_report:
        import webbrowser

        webbrowser.open(html.as_uri())


# --------------------------------------------------------------------------- scan
@app.command()
def scan(
    path: Annotated[Path, typer.Argument(help="File or directory to scan.")] = Path("."),
    fail_within_days: Annotated[
        int, typer.Option(help="Exit 1 if a model retires within N days.")
    ] = 30,
    live: Annotated[
        bool,
        typer.Option(
            "--live", help="Use OpenAI's List Models API shutdown dates (needs OPENAI_API_KEY)."
        ),
    ] = False,
    output: Annotated[str, typer.Option("--output", "-o", help="table | json")] = "table",
    config: ConfigOpt = None,
    verbose: VerboseOpt = False,
) -> None:
    """Find model ids in code and flag upcoming retirements and floating aliases."""
    import json

    from shiftwise.providers.base import MissingAPIKeyError
    from shiftwise.scan.scanner import deprecations_meta, fetch_openai_shutdowns, should_fail
    from shiftwise.scan.scanner import scan as do_scan

    _setup_logging(verbose)
    if not path.exists():
        raise _fail(f"{path} does not exist.")
    overrides = {}
    if live:
        try:
            overrides = fetch_openai_shutdowns()
        except MissingAPIKeyError as e:
            raise _fail(str(e)) from e
        except Exception as e:
            err_console.print(
                f"[yellow]--live lookup failed ({type(e).__name__}); using the bundled table.[/]"
            )
    findings = do_scan(path, fail_within_days=fail_within_days, overrides=overrides)
    failed = should_fail(findings)
    if output == "json":
        print(
            json.dumps(
                {
                    "findings": [f.to_dict() for f in findings],
                    "fail": failed,
                    **deprecations_meta(),
                },
                indent=2,
            )
        )
        raise typer.Exit(EXIT_NO_GO if failed else EXIT_OK)
    if not findings:
        console.print(f"No known or floating model ids found in {path}.")
        raise typer.Exit(EXIT_OK)
    style = {"ERROR": "bold red", "WARN": "yellow", "INFO": "dim"}
    table = Table(title=f"Model references in {path}")
    for col in ("level", "location", "model", "retires", "days left", "replacement / note"):
        table.add_column(col)
    for f in findings:
        level = (
            "RETIRED"
            if f.level == "ERROR"
            else ("ALIAS" if f.kind == "floating_alias" else f.level)
        )
        days = "" if f.days_remaining is None else str(f.days_remaining)
        extra = " · ".join(x for x in (f.replacement and f"-> {f.replacement}", f.note) if x)
        table.add_row(
            f"[{style[f.level]}]{level}[/]",
            f"{f.path}:{f.line}",
            f.model,
            f.shutdown or "",
            days,
            extra,
        )
    console.print(table)
    meta = deprecations_meta()
    console.print(
        f"[dim]Retirement data last verified {meta['last_verified']}; always confirm on the provider's deprecation page.[/]"
    )
    if failed:
        console.print(
            f"[bold red]Found retired models or retirements within {fail_within_days} days.[/]"
        )
    raise typer.Exit(EXIT_NO_GO if failed else EXIT_OK)


# --------------------------------------------------------------------------- cache
@cache_app.command("clear")
def cache_clear(config: ConfigOpt = None, verbose: VerboseOpt = False) -> None:
    """Delete every cached model response."""
    from shiftwise.core.cache import ResponseCache
    from shiftwise.storage.db import workspace_dir

    cfg = _load(config, verbose)
    n = ResponseCache(workspace_dir(cfg.base_dir) / "cache.db").clear()
    console.print(f"Cleared {n} cached response(s).")


def _safe_streams() -> None:
    """Never crash on characters the terminal's code page can't encode (e.g. cp1252 on Windows)."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            with contextlib.suppress(ValueError, OSError):
                reconfigure(errors="replace")


def main() -> None:
    """Console-script entry point."""
    _safe_streams()
    app()


if __name__ == "__main__":  # pragma: no cover
    main()
