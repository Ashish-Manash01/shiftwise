"""SQLite storage for runs, cases, outputs, results and fixes.

Everything lives under ``<project>/.shiftwise/`` so it never pollutes the user's repo.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from shiftwise.core.models import CaseResult, ModelOutput, RunSummary, TestCase

WORKSPACE_DIRNAME = ".shiftwise"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'run',
    from_model TEXT,
    to_model TEXT,
    status TEXT NOT NULL,
    meta_json TEXT,
    summary_json TEXT
);
CREATE TABLE IF NOT EXISTS cases (
    run_id TEXT NOT NULL,
    case_id TEXT NOT NULL,
    prompt_id TEXT NOT NULL,
    case_json TEXT NOT NULL,
    PRIMARY KEY (run_id, case_id)
);
CREATE TABLE IF NOT EXISTS outputs (
    run_id TEXT NOT NULL,
    case_id TEXT NOT NULL,
    role TEXT NOT NULL,
    model TEXT NOT NULL,
    repeat_idx INTEGER NOT NULL DEFAULT 0,
    output_json TEXT NOT NULL,
    PRIMARY KEY (run_id, case_id, role, model, repeat_idx)
);
CREATE TABLE IF NOT EXISTS results (
    run_id TEXT NOT NULL,
    model TEXT NOT NULL,
    case_id TEXT NOT NULL,
    result_json TEXT NOT NULL,
    PRIMARY KEY (run_id, model, case_id)
);
CREATE TABLE IF NOT EXISTS fixes (
    run_id TEXT NOT NULL,
    prompt_id TEXT NOT NULL,
    fix_json TEXT NOT NULL,
    PRIMARY KEY (run_id, prompt_id)
);
"""


def workspace_dir(base: Path | None = None, create: bool = True) -> Path:
    """Return ``<base>/.shiftwise``, creating it (with a self-ignoring .gitignore) if needed."""
    ws = (base or Path.cwd()) / WORKSPACE_DIRNAME
    if create:
        ws.mkdir(parents=True, exist_ok=True)
        gi = ws / ".gitignore"
        if not gi.exists():
            gi.write_text("# Created by shiftwise: keep runs, cache and reports out of git\n*\n")
    return ws


def new_run_id() -> str:
    """Return a sortable, human-readable run id like ``20261201-153012-ab12cd``."""
    return datetime.now(UTC).strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]


def utcnow_iso() -> str:
    """Current UTC time as an ISO-8601 string."""
    return datetime.now(UTC).isoformat(timespec="seconds")


class Database:
    """Thin wrapper around a SQLite database file."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(_SCHEMA)

    @classmethod
    def for_project(cls, base: Path | None = None) -> Database:
        """Open (or create) the run database for the project rooted at ``base``."""
        return cls(workspace_dir(base) / "shiftwise.db")

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # ---- runs -------------------------------------------------------------------------
    def create_run(
        self,
        run_id: str,
        from_model: str | None,
        to_model: str | None,
        kind: str = "run",
        meta: dict[str, Any] | None = None,
    ) -> None:
        with self._conn() as c:
            c.execute(
                "INSERT INTO runs (run_id, created_at, kind, from_model, to_model, status, meta_json)"
                " VALUES (?, ?, ?, ?, ?, 'running', ?)",
                (run_id, utcnow_iso(), kind, from_model, to_model, json.dumps(meta or {})),
            )

    def update_run(
        self,
        run_id: str,
        status: str | None = None,
        summary: RunSummary | dict[str, Any] | None = None,
        meta: dict[str, Any] | None = None,
    ) -> None:
        sets, vals = [], []
        if status is not None:
            sets.append("status = ?")
            vals.append(status)
        if summary is not None:
            data = summary.model_dump() if isinstance(summary, RunSummary) else summary
            sets.append("summary_json = ?")
            vals.append(json.dumps(data, default=str))
        if meta is not None:
            sets.append("meta_json = ?")
            vals.append(json.dumps(meta, default=str))
        if not sets:
            return
        vals.append(run_id)
        with self._conn() as c:
            c.execute(f"UPDATE runs SET {', '.join(sets)} WHERE run_id = ?", vals)

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._conn() as c:
            row = c.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        return self._run_row(row) if row else None

    def resolve_run_id(self, ref: str) -> str | None:
        """Resolve ``latest`` or a unique run-id prefix to a full run id."""
        with self._conn() as c:
            if ref == "latest":
                row = c.execute(
                    "SELECT run_id FROM runs ORDER BY created_at DESC, run_id DESC LIMIT 1"
                ).fetchone()
                return str(row["run_id"]) if row else None
            rows = c.execute("SELECT run_id FROM runs WHERE run_id LIKE ?", (ref + "%",)).fetchall()
        return str(rows[0]["run_id"]) if len(rows) == 1 else None

    def list_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT * FROM runs ORDER BY created_at DESC, run_id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._run_row(r) for r in rows]

    @staticmethod
    def _run_row(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["meta"] = json.loads(d.pop("meta_json") or "{}")
        s = d.pop("summary_json")
        d["summary"] = json.loads(s) if s else None
        return d

    # ---- cases ------------------------------------------------------------------------
    def save_cases(self, run_id: str, cases: list[TestCase]) -> None:
        with self._conn() as c:
            c.executemany(
                "INSERT OR REPLACE INTO cases (run_id, case_id, prompt_id, case_json) VALUES (?, ?, ?, ?)",
                [(run_id, tc.id, tc.prompt_id, tc.model_dump_json()) for tc in cases],
            )

    def load_cases(self, run_id: str) -> list[TestCase]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT case_json FROM cases WHERE run_id = ? ORDER BY rowid", (run_id,)
            ).fetchall()
        return [TestCase.model_validate_json(r["case_json"]) for r in rows]

    # ---- outputs ----------------------------------------------------------------------
    def save_output(
        self,
        run_id: str,
        case_id: str,
        role: str,
        model: str,
        output: ModelOutput,
        repeat_idx: int = 0,
    ) -> None:
        with self._conn() as c:
            c.execute(
                "INSERT OR REPLACE INTO outputs (run_id, case_id, role, model, repeat_idx, output_json)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (run_id, case_id, role, model, repeat_idx, output.model_dump_json()),
            )

    def load_outputs(self, run_id: str) -> list[dict[str, Any]]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT case_id, role, model, repeat_idx, output_json FROM outputs WHERE run_id = ?"
                " ORDER BY rowid",
                (run_id,),
            ).fetchall()
        return [
            {
                "case_id": r["case_id"],
                "role": r["role"],
                "model": r["model"],
                "repeat_idx": r["repeat_idx"],
                "output": ModelOutput.model_validate_json(r["output_json"]),
            }
            for r in rows
        ]

    # ---- results ----------------------------------------------------------------------
    def save_results(self, run_id: str, model: str, results: list[CaseResult]) -> None:
        with self._conn() as c:
            c.executemany(
                "INSERT OR REPLACE INTO results (run_id, model, case_id, result_json) VALUES (?, ?, ?, ?)",
                [(run_id, model, r.case_id, r.model_dump_json()) for r in results],
            )

    def load_results(self, run_id: str, model: str | None = None) -> list[CaseResult]:
        q = "SELECT result_json FROM results WHERE run_id = ?"
        args: list[Any] = [run_id]
        if model:
            q += " AND model = ?"
            args.append(model)
        with self._conn() as c:
            rows = c.execute(q + " ORDER BY rowid", args).fetchall()
        return [CaseResult.model_validate_json(r["result_json"]) for r in rows]

    # ---- fixes ------------------------------------------------------------------------
    def save_fix(self, run_id: str, prompt_id: str, fix: dict[str, Any]) -> None:
        with self._conn() as c:
            c.execute(
                "INSERT OR REPLACE INTO fixes (run_id, prompt_id, fix_json) VALUES (?, ?, ?)",
                (run_id, prompt_id, json.dumps(fix, default=str)),
            )

    def load_fixes(self, run_id: str) -> list[dict[str, Any]]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT fix_json FROM fixes WHERE run_id = ? ORDER BY rowid", (run_id,)
            ).fetchall()
        return [json.loads(r["fix_json"]) for r in rows]
