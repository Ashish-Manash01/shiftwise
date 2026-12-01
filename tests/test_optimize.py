from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from shiftwise.cli import app
from shiftwise.optimize.optimizer import headline, mark_pareto
from shiftwise.storage.db import Database

runner = CliRunner()
QUICKSTART = Path(__file__).parent.parent / "examples" / "quickstart"


@pytest.fixture
def quickstart(project: Path) -> Path:
    shutil.copytree(
        QUICKSTART, project, dirs_exist_ok=True, ignore=shutil.ignore_patterns(".shiftwise")
    )
    return project


def test_mark_pareto() -> None:
    rows = [
        {"model": "a", "quality": 1.0, "cost_usd": 10.0},
        {"model": "b", "quality": 0.9, "cost_usd": 2.0},
        {"model": "c", "quality": 0.8, "cost_usd": 5.0},  # dominated by b
        {"model": "d", "quality": 0.5, "cost_usd": 0.1},
        {"model": "e", "quality": 0.99, "cost_usd": None},  # unknown cost: excluded
    ]
    for r in rows:
        r["pareto"] = False
    mark_pareto(rows)
    assert [r["model"] for r in rows if r["pareto"]] == ["a", "b", "d"]


def test_headline() -> None:
    assert (
        headline({"model": "m/b", "quality": 0.97, "cost_ratio": 0.4}, "m/a")
        == "m/b keeps 97% quality at 40% of the cost of m/a"
    )
    assert "cost unknown" in headline({"model": "m/b", "quality": 0.5, "cost_ratio": None}, "m/a")


def test_optimize_quickstart(quickstart: Path) -> None:
    r = runner.invoke(app, ["optimize", "--yes"])
    assert r.exit_code == 0, r.output
    assert "Quality vs cost" in r.output and "Per-prompt routing" in r.output
    assert "extract_invoice: keep on mock/gold" in r.output
    assert "summarize_ticket: safe on mock/budget" in r.output
    assert "Projected monthly savings" in r.output

    db = Database.for_project(quickstart)
    run = db.list_runs()[0]
    assert run["kind"] == "optimize" and run["status"] == "done"
    opt = run["meta"]["optimize"]
    rows = {row["model"]: row for row in opt["rows"]}
    assert rows["mock/gold"]["is_baseline"] and rows["mock/gold"]["quality"] == 1.0
    assert (
        rows["mock/budget"]["quality"]
        > rows["mock/candidate"]["quality"]
        > rows["mock/tiny"]["quality"]
    )
    assert (
        rows["mock/tiny"]["pareto"]
        and rows["mock/budget"]["pareto"]
        and not rows["mock/candidate"]["pareto"]
    )
    assert rows["mock/budget"]["cost_ratio"] < 0.2
    recs = {p["prompt_id"]: p for p in opt["per_prompt"]}
    assert recs["classify_sentiment"]["recommended"] == "mock/tiny"
    assert recs["classify_sentiment"]["monthly_savings_usd"] > 0
    assert opt["monthly_savings_usd"] == pytest.approx(
        sum(p["monthly_savings_usd"] or 0 for p in opt["per_prompt"])
    )
    html = (quickstart / ".shiftwise" / "reports" / run["run_id"] / "report.html").read_text(
        encoding="utf-8"
    )
    assert "Cost optimisation" in html and "<svg" in html and "frontier" in html
    assert len(db.load_results(run["run_id"])) == 21 * 3

    r = runner.invoke(app, ["report", run["run_id"], "--format", "html"])
    assert r.exit_code == 0
    assert "Cost optimisation" in (
        quickstart / ".shiftwise" / "reports" / run["run_id"] / "report.html"
    ).read_text(encoding="utf-8")


def test_optimize_cli_validation(quickstart: Path) -> None:
    r = runner.invoke(app, ["optimize", "--candidates", " , "])
    assert r.exit_code == 2 and "No candidates" in r.output
    r = runner.invoke(
        app, ["optimize", "--candidates", "mock/tiny", "--budget", "0.0000001"], input="n\n"
    )
    assert r.exit_code == 3


def test_optimize_no_baseline(project: Path) -> None:
    (project / "c.jsonl").write_text('{"messages": [{"role": "user", "content": "x"}]}\n')
    r = runner.invoke(app, ["optimize", "--candidates", "mock/gold", "--cases", "c.jsonl"])
    assert r.exit_code == 2 and "No baseline" in r.output
