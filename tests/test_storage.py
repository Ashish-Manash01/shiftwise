from __future__ import annotations

from pathlib import Path

from shiftwise.core.models import CaseResult, ModelOutput
from shiftwise.storage.db import Database, new_run_id, workspace_dir
from tests.conftest import make_case


def test_workspace_dir_self_ignores(tmp_path: Path) -> None:
    ws = workspace_dir(tmp_path)
    assert ws.name == ".shiftwise"
    assert (ws / ".gitignore").read_text().strip().endswith("*")


def test_roundtrip(tmp_path: Path) -> None:
    db = Database.for_project(tmp_path)
    rid = new_run_id()
    db.create_run(rid, "mock/a", "mock/b", meta={"x": 1})
    cases = [make_case(user="a"), make_case(user="b")]
    db.save_cases(rid, cases)
    assert [c.id for c in db.load_cases(rid)] == [c.id for c in cases]

    out = ModelOutput(text="hi", latency_ms=5)
    db.save_output(rid, cases[0].id, "candidate", "mock/b", out, repeat_idx=1)
    rows = db.load_outputs(rid)
    assert rows[0]["output"].text == "hi" and rows[0]["repeat_idx"] == 1

    res = CaseResult(case_id=cases[0].id, prompt_id="p1", baseline=out, candidate=out)
    db.save_results(rid, "mock/b", [res])
    assert db.load_results(rid)[0].case_id == cases[0].id
    assert db.load_results(rid, "other") == []

    db.save_fix(rid, "p1", {"prompt_id": "p1", "resolved": True})
    assert db.load_fixes(rid) == [{"prompt_id": "p1", "resolved": True}]

    db.update_run(rid, status="done", summary={"verdict": "GO"}, meta={"y": 2})
    db.update_run(rid)  # no-op
    run = db.get_run(rid)
    assert (
        run
        and run["status"] == "done"
        and run["summary"]["verdict"] == "GO"
        and run["meta"] == {"y": 2}
    )
    assert db.get_run("missing") is None


def test_resolve_run_id(tmp_path: Path) -> None:
    db = Database.for_project(tmp_path)
    assert db.resolve_run_id("latest") is None
    db.create_run("20260101-000000-aaaaaa", "a", "b")
    db.create_run("20260102-000000-bbbbbb", "a", "b")
    assert db.resolve_run_id("20260101") == "20260101-000000-aaaaaa"
    assert db.resolve_run_id("2026") is None  # ambiguous
    assert len(db.list_runs()) == 2
