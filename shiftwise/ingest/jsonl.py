"""Native JSONL format: one ``TestCase`` object per line.

Minimal line::

    {"prompt_id": "greet", "messages": [{"role": "user", "content": "Hi"}]}

Optional keys: ``id``, ``tools``, ``params``, ``expected_output``, ``expected_schema``,
``baseline_output`` (a string or a ModelOutput object), ``tags``, ``metadata``.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import ValidationError

from shiftwise.core.models import TestCase
from shiftwise.ingest.base import IngestError, read_json_records


def load_jsonl(path: Path) -> list[TestCase]:
    """Load native-format cases."""
    cases = []
    for i, rec in enumerate(read_json_records(path), 1):
        bo = rec.get("baseline_output")
        if isinstance(bo, str):
            rec["baseline_output"] = {"text": bo, "source": "log"}
        elif isinstance(bo, dict):
            bo.setdefault("source", "log")
        try:
            cases.append(TestCase.model_validate(rec))
        except ValidationError as e:
            raise IngestError(
                f"{path}: record {i} is not a valid test case: {e.errors()[0]['msg']}"
            ) from e
    return cases
