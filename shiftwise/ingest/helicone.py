"""Helicone request export (JSON or JSONL).

Each record holds the OpenAI-format ``request_body`` and ``response_body`` (or ``request`` /
``response`` objects containing them). ``prompt_id`` comes from Helicone custom properties
(``properties.prompt_id`` / ``Prompt-Id``), ``prompt_id`` or the request's ``user``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from shiftwise.core.models import TestCase
from shiftwise.ingest.base import IngestError, read_json_records
from shiftwise.ingest.openai_chat import case_from_record


def _body(rec: dict[str, Any], key: str) -> dict[str, Any] | None:
    val = rec.get(f"{key}_body")
    if val is None and isinstance(rec.get(key), dict):
        inner = rec[key]
        val = inner.get("body", inner)
    if isinstance(val, str):
        try:
            val = json.loads(val)
        except json.JSONDecodeError:
            return None
    return val if isinstance(val, dict) else None


def _prompt_id(rec: dict[str, Any]) -> str | None:
    props = rec.get("properties") or rec.get("request_properties") or {}
    if isinstance(props, dict):
        for key in (
            "prompt_id",
            "Prompt-Id",
            "prompt-id",
            "Helicone-Property-Prompt-Id",
            "feature",
        ):
            if props.get(key):
                return str(props[key])
    val = rec.get("prompt_id") or rec.get("helicone_prompt_id")
    return str(val) if val else None


def load_helicone(path: Path) -> list[TestCase]:
    """Load Helicone request records as test cases."""
    cases = []
    for i, rec in enumerate(read_json_records(path), 1):
        req = _body(rec, "request")
        if req is None or "messages" not in req:
            raise IngestError(f"{path}: record {i} has no request_body with messages")
        resp = _body(rec, "response")
        meta: dict[str, Any] = {}
        pid = _prompt_id(rec)
        if pid:
            meta["prompt_id"] = pid
        if rec.get("request_id") or rec.get("id"):
            meta["helicone_request_id"] = rec.get("request_id") or rec.get("id")
        case = case_from_record({"request": req, "response": resp, "metadata": meta})
        latency = rec.get("delay_ms") or rec.get("latency")
        if case.baseline_output is not None:
            if isinstance(latency, (int, float)):
                case.baseline_output.latency_ms = float(latency)
            if case.baseline_output.input_tokens is None and rec.get("prompt_tokens") is not None:
                case.baseline_output.input_tokens = int(rec["prompt_tokens"])
            if (
                case.baseline_output.output_tokens is None
                and rec.get("completion_tokens") is not None
            ):
                case.baseline_output.output_tokens = int(rec["completion_tokens"])
        cases.append(case)
    return cases
