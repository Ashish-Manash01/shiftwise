"""Shiftwise command-line interface."""

from __future__ import annotations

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

    console.print(f"[green]Created[/] {cfg_path}")
    console.print(f"[green]Created[/] {cases_path}" if cases_path.exists() else "")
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
    for col in ("run id", "created", "kind", "from", "to", "status", "pass rate", "verdict"):
        table.add_column(col)
    for r in rows:
        s = r.get("summary") or {}
        pr = s.get("pass_rate")
        table.add_row(
            r["run_id"],
            r["created_at"],
            r["kind"],
            r["from_model"] or "",
            r["to_model"] or "",
            r["status"],
            f"{pr:.0%}" if isinstance(pr, (int, float)) else "",
            s.get("verdict", ""),
        )
    console.print(table)


def main() -> None:
    """Console-script entry point."""
    app()


if __name__ == "__main__":  # pragma: no cover
    main()
