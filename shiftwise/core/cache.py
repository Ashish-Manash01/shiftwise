"""SQLite response cache keyed by hash(model, messages, tools, params, repeat index)."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from shiftwise.core.models import ModelOutput, TestCase, stable_hash


class ResponseCache:
    """Persistent cache of successful model outputs. Errors are never cached."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.execute(
                "CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, model TEXT NOT NULL,"
                " output_json TEXT NOT NULL, created_at TEXT NOT NULL)"
            )

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=30)
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    @staticmethod
    def key(model: str, case: TestCase, params: dict[str, Any], repeat_idx: int = 0) -> str:
        """Cache key for one call. Repeats get distinct keys so variance can be measured."""
        return stable_hash(
            {
                "model": model,
                "messages": [m.model_dump(exclude_defaults=True) for m in case.messages],
                "tools": [t.model_dump() for t in case.tools],
                "params": params,
                "repeat": repeat_idx,
            },
            length=32,
        )

    def get(self, key: str) -> ModelOutput | None:
        """Return the cached output for ``key`` (marked ``source="cache"``) or None."""
        with self._conn() as c:
            row = c.execute("SELECT output_json FROM cache WHERE key = ?", (key,)).fetchone()
        if row is None:
            return None
        out = ModelOutput.model_validate_json(row[0])
        out.source = "cache"
        return out

    def put(self, key: str, model: str, output: ModelOutput) -> None:
        """Store a successful output."""
        if output.error is not None:
            return
        with self._conn() as c:
            c.execute(
                "INSERT OR REPLACE INTO cache (key, model, output_json, created_at) VALUES (?, ?, ?, ?)",
                (
                    key,
                    model,
                    output.model_dump_json(),
                    datetime.now(UTC).isoformat(timespec="seconds"),
                ),
            )

    def clear(self) -> int:
        """Delete every cached entry; returns how many were removed."""
        with self._conn() as c:
            n = int(c.execute("SELECT COUNT(*) FROM cache").fetchone()[0])
            c.execute("DELETE FROM cache")
        return n

    def count(self) -> int:
        """Number of cached entries."""
        with self._conn() as c:
            return int(c.execute("SELECT COUNT(*) FROM cache").fetchone()[0])
