"""Simple CSV onboarding format.

Columns: ``prompt_id, system, user, expected_output``. Optional: ``baseline_output``, ``tags``
(semicolon-separated).
"""

from __future__ import annotations

import csv
from pathlib import Path

from shiftwise.core.models import Message, ModelOutput, TestCase
from shiftwise.ingest.base import IngestError

REQUIRED = ("user",)


def load_csv(path: Path) -> list[TestCase]:
    """Load cases from a CSV file."""
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        cols = [c.strip() for c in (reader.fieldnames or [])]
        missing = [c for c in REQUIRED if c not in cols]
        if missing:
            raise IngestError(
                f"{path}: missing required column(s) {missing}; "
                "expected prompt_id, system, user, expected_output"
            )
        cases = []
        for raw in reader:
            row = {(k or "").strip(): (v or "") for k, v in raw.items()}
            if not row.get("user", "").strip():
                continue
            msgs = []
            if row.get("system", "").strip():
                msgs.append(Message(role="system", content=row["system"]))
            msgs.append(Message(role="user", content=row["user"]))
            baseline = row.get("baseline_output", "")
            cases.append(
                TestCase(
                    prompt_id=row.get("prompt_id", "").strip() or "default",
                    messages=msgs,
                    expected_output=row.get("expected_output") or None,
                    baseline_output=ModelOutput(text=baseline, source="log") if baseline else None,
                    tags=[t.strip() for t in row.get("tags", "").split(";") if t.strip()],
                )
            )
    return cases
