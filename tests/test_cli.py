from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from shiftwise.cli import app
from tests.conftest import FIXTURES

runner = CliRunner()


def test_help_and_version() -> None:
    r = runner.invoke(app, ["--help"])
    assert r.exit_code == 0 and "Switch LLMs safely" in r.output
    r = runner.invoke(app, ["--version"])
    assert r.exit_code == 0 and "shiftwise" in r.output


def test_init_creates_files(project: Path) -> None:
    r = runner.invoke(app, ["init", "--yes"])
    assert r.exit_code == 0, r.output
    assert (project / "shiftwise.yaml").exists()
    assert (project / "cases.jsonl").exists()
    assert ".shiftwise/" in (project / ".gitignore").read_text()
    r = runner.invoke(app, ["init", "--yes"])
    assert r.exit_code == 2 and "already exists" in r.output
    r = runner.invoke(app, ["init", "--yes", "--force", "--demo"])
    assert r.exit_code == 0
    assert "mock/candidate" in (project / "shiftwise.yaml").read_text()


QUICKSTART = Path(__file__).parent.parent / "examples" / "quickstart"


@pytest.fixture
def quickstart(project: Path) -> Path:
    """A copy of the offline quickstart example as the working directory."""
    shutil.copytree(
        QUICKSTART, project, dirs_exist_ok=True, ignore=shutil.ignore_patterns(".shiftwise")
    )
    return project


def test_ingest_command(project: Path) -> None:
    r = runner.invoke(app, ["ingest", str(FIXTURES / "openai_chat.jsonl"), "--out", "out.jsonl"])
    assert r.exit_code == 0, r.output
    assert "openai_chat" in r.output and "logged baseline" in r.output
    assert len((project / "out.jsonl").read_text().splitlines()) == 3
    r = runner.invoke(app, ["ingest", "missing.jsonl"])
    assert r.exit_code == 2


def test_estimate_command(quickstart: Path) -> None:
    r = runner.invoke(app, ["estimate"])
    assert r.exit_code == 0, r.output
    assert "Estimated total" in r.output and "mock/candidate" in r.output
    r = runner.invoke(app, ["estimate", "--to", "openai/unknown-x", "--from", "openai/gpt-5"])
    assert r.exit_code == 0 and "unknown" in r.output


def test_estimate_requires_cases_and_model(project: Path) -> None:
    r = runner.invoke(app, ["estimate", "--to", "mock/gold"])
    assert r.exit_code == 2 and "No cases" in r.output
    r = runner.invoke(app, ["estimate"])
    assert r.exit_code == 2 and "No candidate model" in r.output


def test_run_stores_outputs(quickstart: Path) -> None:
    from shiftwise.storage.db import Database

    r = runner.invoke(app, ["run", "--yes"])
    assert r.exit_code in (0, 1), r.output
    db = Database.for_project(quickstart)
    run = db.list_runs()[0]
    outs = db.load_outputs(run["run_id"])
    assert sum(o["role"] == "baseline" for o in outs) == 21
    assert sum(o["role"] == "candidate" for o in outs) == 21
    r = runner.invoke(app, ["runs"])
    assert r.exit_code == 0 and "mock" in r.output


def test_run_budget_decline(quickstart: Path) -> None:
    r = runner.invoke(app, ["run", "--budget", "0.000001"], input="n\n")
    assert r.exit_code == 3 and "nothing was sent" in r.output


def test_run_missing_api_key(quickstart: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    r = runner.invoke(app, ["run", "--yes", "--to", "openai/gpt-6.1-sol"])
    assert r.exit_code == 2 and "OPENAI_API_KEY not set" in r.output


def test_cache_clear(quickstart: Path) -> None:
    runner.invoke(app, ["run", "--yes"])
    r = runner.invoke(app, ["cache", "clear"])
    assert r.exit_code == 0 and "Cleared" in r.output


def test_runs_empty_and_bad_config(project: Path) -> None:
    r = runner.invoke(app, ["runs"])
    assert r.exit_code == 0 and "No runs yet" in r.output
    (project / "bad.yaml").write_text("version: 9\n")
    r = runner.invoke(app, ["runs", "--config", "bad.yaml"])
    assert r.exit_code == 2
