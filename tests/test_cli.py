from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from shiftwise.cli import app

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


def test_runs_empty_and_bad_config(project: Path) -> None:
    r = runner.invoke(app, ["runs"])
    assert r.exit_code == 0 and "No runs yet" in r.output
    (project / "bad.yaml").write_text("version: 9\n")
    r = runner.invoke(app, ["runs", "--config", "bad.yaml"])
    assert r.exit_code == 2
