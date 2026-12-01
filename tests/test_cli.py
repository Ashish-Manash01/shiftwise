from __future__ import annotations

import json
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


def test_run_full_report_and_verdict(quickstart: Path) -> None:
    from shiftwise.storage.db import Database

    r = runner.invoke(app, ["run", "--yes"])
    assert r.exit_code == 1, r.output  # NO_GO -> exit 1
    assert "NO_GO" in r.output and "extract_invoice" in r.output
    db = Database.for_project(quickstart)
    run = db.list_runs()[0]
    assert run["status"] == "done" and run["summary"]["verdict"] == "NO_GO"
    s = run["summary"]
    assert s["by_regression_type"]["FORMAT_BROKEN"] == 6
    assert s["by_regression_type"]["TOOL_CALL_MISSING"] == 5
    assert s["by_prompt"]["classify_sentiment"]["pass_rate"] == 1.0
    html = quickstart / ".shiftwise" / "reports" / run["run_id"] / "report.html"
    assert html.exists() and "NO GO" in html.read_text(encoding="utf-8")

    r = runner.invoke(app, ["report", "latest", "--format", "md"])
    assert r.exit_code == 0 and "<!-- shiftwise-report -->" in r.output
    r = runner.invoke(app, ["report", run["run_id"][:15], "--format", "json"])
    assert r.exit_code == 0 and "report.json" in r.output
    r = runner.invoke(app, ["report", "nope"])
    assert r.exit_code == 2
    r = runner.invoke(app, ["report", "latest", "--format", "pdf"])
    assert r.exit_code == 2


def test_run_go_when_models_match(quickstart: Path) -> None:
    r = runner.invoke(app, ["run", "--yes", "--to", "mock/gold"])
    assert r.exit_code == 0, r.output
    assert "Verdict: GO" in r.output


def test_run_fix_then_apply(quickstart: Path) -> None:
    r = runner.invoke(app, ["run", "--yes", "--fix"])
    assert r.exit_code == 0, r.output
    assert "GO_WITH_FIXES" in r.output and "resolved" in r.output
    prompt_file = quickstart / "prompts" / "extract_invoice.system.txt"
    before = prompt_file.read_text()
    # Declining leaves the file untouched.
    r = runner.invoke(app, ["apply", "latest"], input="n\n")
    assert r.exit_code == 0 and "Skipped" in r.output and prompt_file.read_text() == before
    assert "source file is unknown" in r.output  # get_weather has no source configured
    # Accepting writes the fix to the configured source file only.
    r = runner.invoke(app, ["apply", "latest"], input="y\n")
    assert r.exit_code == 0 and "Updated" in r.output, r.output
    assert "valid JSON only" in prompt_file.read_text()
    r = runner.invoke(app, ["apply", "latest", "--yes"])
    assert "Already applied" in r.output


def test_fix_command_on_existing_run(quickstart: Path) -> None:
    runner.invoke(app, ["run", "--yes"])
    r = runner.invoke(app, ["fix", "latest"])
    assert r.exit_code == 0, r.output
    assert "Fix proposal" in r.output and "GO_WITH_FIXES" in r.output
    r = runner.invoke(app, ["apply", "nope"])
    assert r.exit_code == 2


def test_apply_without_fixes(quickstart: Path) -> None:
    runner.invoke(app, ["run", "--yes"])
    r = runner.invoke(app, ["apply", "latest"])
    assert r.exit_code == 2 and "no proposed fixes" in r.output


def test_repeats_detect_nondeterminism(project: Path) -> None:
    from shiftwise.storage.db import Database

    (project / "shiftwise.yaml").write_text(
        "models: {from: mock/gold, to: mock/gold+flaky}\ncomparators: {default: [json_valid]}\n"
    )
    lines = [
        json.dumps(
            {
                "prompt_id": "j",
                "messages": [{"role": "user", "content": f"case {i}"}],
                "expected_output": json.dumps({"a": i}),
            }
        )
        for i in range(3)
    ]
    (project / "c.jsonl").write_text("\n".join(lines) + "\n")
    r = runner.invoke(app, ["run", "--yes", "--cases", "c.jsonl", "--repeats", "3"])
    assert r.exit_code == 0, r.output  # mostly-passing flakiness is low severity
    run = Database.for_project(project).list_runs()[0]
    results = Database.for_project(project).load_results(run["run_id"])
    assert all("NONDETERMINISTIC" in x.regression_types for x in results)
    assert all(x.repeat_outcomes == [True, False, True] and x.severity == "low" for x in results)


def test_run_with_redaction(project: Path) -> None:
    from shiftwise.storage.db import Database

    (project / "shiftwise.yaml").write_text(
        "models: {from: mock/gold, to: mock/gold}\nprivacy:\n  redact: true\n"
        "  custom_patterns: [{name: emp, regex: 'EMP-\\d{6}'}]\n"
    )
    (project / "c.jsonl").write_text(
        '{"messages": [{"role": "user", "content": "I am EMP-123456, mail ann@example.com"}], "expected_output": "Hi ann@example.com"}\n'
    )
    r = runner.invoke(app, ["run", "--yes", "--cases", "c.jsonl"])
    assert r.exit_code == 0, r.output
    assert "Redacted:" in r.output and "EMAIL=2" in r.output and "ann@example.com" not in r.output
    db = Database.for_project(project)
    rid = db.list_runs()[0]["run_id"]
    stored = db.load_cases(rid)[0].model_dump_json() + str(
        [o["output"] for o in db.load_outputs(rid)]
    )
    assert "ann@example.com" not in stored and "EMP-123456" not in stored


def test_ingest_redact(project: Path) -> None:
    r = runner.invoke(
        app, ["ingest", str(FIXTURES / "helicone_export.jsonl"), "--redact", "-o", "x.jsonl"]
    )
    assert r.exit_code == 0 and "EMAIL=" in r.output
    assert "ann@example.com" not in (project / "x.jsonl").read_text()


def test_safe_streams_on_legacy_codepage(monkeypatch: pytest.MonkeyPatch) -> None:
    import io
    import sys

    from shiftwise.cli import _safe_streams

    buf = io.BytesIO()
    legacy = io.TextIOWrapper(buf, encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", legacy)
    monkeypatch.setattr(sys, "stderr", legacy)
    _safe_streams()
    legacy.write("verdict → 🔴 NO GO")  # would raise UnicodeEncodeError without the fix
    legacy.flush()
    assert buf.getvalue() == b"verdict ? ? NO GO"


def test_action_and_workflow_are_valid_yaml() -> None:
    import yaml

    root = Path(__file__).parent.parent
    action = yaml.safe_load((root / "action.yml").read_text(encoding="utf-8"))
    assert action["runs"]["using"] == "composite"
    assert {"config", "from", "to", "fail-on", "budget"} <= set(action["inputs"])
    assert {"verdict", "pass-rate", "run-id"} <= set(action["outputs"])
    wf = yaml.safe_load((root / "examples" / "github-workflow.yml").read_text(encoding="utf-8"))
    assert "migration-check" in wf["jobs"]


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
