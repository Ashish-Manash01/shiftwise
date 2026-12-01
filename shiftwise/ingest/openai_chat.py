"""OpenAI chat-completions request/response logs.

Accepted record shapes (JSONL or a JSON array):

* ``{"request": {...chat.completions.create kwargs...}, "response": {...}, "metadata": {...}}``
* ``{"model": ..., "messages": [...], "tools": [...], "response": {...}}``
* ``{"messages": [...], "choices": [...], "usage": {...}}``

``prompt_id`` comes from ``metadata.prompt_id``, ``prompt_id``, ``metadata.feature`` or
``user``; otherwise cases are grouped by a hash of their system prompt.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from shiftwise.core.models import Message, TestCase, stable_hash
from shiftwise.ingest.base import (
    IngestError,
    baseline_from_openai_response,
    read_json_records,
    tool_calls_from_openai,
    tools_from_openai,
)

PARAM_KEYS = (
    "temperature",
    "top_p",
    "max_tokens",
    "max_completion_tokens",
    "response_format",
    "stop",
    "seed",
    "tool_choice",
    "reasoning_effort",
)


def messages_from_openai(raw: list[dict[str, Any]]) -> list[Message]:
    """Convert OpenAI-format messages (including tool turns) to normalized messages."""
    out = []
    for m in raw:
        role = m.get("role")
        if role == "developer":
            role = "system"
        if role == "function":
            role = "tool"
        if role not in ("system", "user", "assistant", "tool"):
            continue
        out.append(
            Message(
                role=role,
                content=m.get("content") or "",
                name=m.get("name"),
                tool_call_id=m.get("tool_call_id"),
                tool_calls=tool_calls_from_openai(m.get("tool_calls")),
            )
        )
    return out


def prompt_id_for(rec: dict[str, Any], req: dict[str, Any], messages: list[Message]) -> str:
    """Pick a prompt id from metadata, or group by the system prompt."""
    meta = {**(req.get("metadata") or {}), **(rec.get("metadata") or {})}
    for val in (meta.get("prompt_id"), rec.get("prompt_id"), meta.get("feature"), req.get("user")):
        if val:
            return str(val)
    system = next((m.text() for m in messages if m.role == "system"), None)
    return f"sys-{stable_hash(system, 8)}" if system else "default"


def case_from_record(rec: dict[str, Any]) -> TestCase:
    """Build one TestCase from one log record."""
    req = rec["request"] if isinstance(rec.get("request"), dict) else rec
    if "messages" not in req:
        raise IngestError("record has no 'messages'")
    messages = messages_from_openai(req["messages"])
    if isinstance(rec.get("response"), dict):
        resp: dict[str, Any] | None = rec["response"]
    else:
        resp = rec if "choices" in rec else None
    baseline = baseline_from_openai_response(resp)
    if baseline and not baseline.model:
        baseline.model = req.get("model")
    meta = dict(rec.get("metadata") or {})
    if req.get("model"):
        meta.setdefault("logged_model", req["model"])
    return TestCase(
        prompt_id=prompt_id_for(rec, req, messages),
        messages=messages,
        tools=tools_from_openai(req.get("tools") or req.get("functions")),
        params={k: req[k] for k in PARAM_KEYS if k in req},
        baseline_output=baseline,
        tags=list(rec.get("tags") or []),
        metadata=meta,
    )


def load_openai_chat(path: Path) -> list[TestCase]:
    """Load OpenAI chat-completions logs."""
    cases = []
    for i, rec in enumerate(read_json_records(path), 1):
        try:
            cases.append(case_from_record(rec))
        except IngestError as e:
            raise IngestError(f"{path}: record {i}: {e}") from e
    return cases
