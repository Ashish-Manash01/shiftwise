"""Langfuse trace / generation export (JSON or JSONL).

Accepts a list of observations, ``{"data": [...]}``, or traces that nest ``observations``.
Only ``GENERATION`` observations are used. Fields read::

    type, name, promptName, model, input, output, modelParameters, usage, metadata, latency

``input`` may be a message list, ``{"messages": [...]}`` or a plain string; ``output`` may be a
message dict, an OpenAI-style response, or a string. ``prompt_id`` comes from ``promptName``,
``metadata.prompt_id`` or ``name``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from shiftwise.core.models import Message, ModelOutput, TestCase
from shiftwise.ingest.base import (
    baseline_from_openai_response,
    read_json_records,
    tool_calls_from_openai,
    tools_from_openai,
)
from shiftwise.ingest.openai_chat import PARAM_KEYS, messages_from_openai


def _generations(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for rec in records:
        nested = rec.get("observations")
        if isinstance(nested, list):
            out.extend(_generations([o for o in nested if isinstance(o, dict)]))
            continue
        if str(rec.get("type", "GENERATION")).upper() == "GENERATION":
            out.append(rec)
    return out


def _messages(inp: Any) -> tuple[list[Message], list[dict[str, Any]]]:
    tools: list[dict[str, Any]] = []
    if isinstance(inp, dict):
        tools = inp.get("tools") or []
        inp = inp.get("messages", inp.get("input", inp.get("prompt", "")))
    if isinstance(inp, str):
        return [Message(role="user", content=inp)], tools
    if isinstance(inp, list):
        return messages_from_openai([m for m in inp if isinstance(m, dict)]), tools
    return [], tools


def _output(
    out: Any, usage: dict[str, Any], model: str | None, latency_ms: float | None
) -> ModelOutput | None:
    if out is None:
        return None
    if isinstance(out, dict) and "choices" in out:
        bo = baseline_from_openai_response(out)
    elif isinstance(out, dict):
        bo = ModelOutput(
            text=out.get("content") if isinstance(out.get("content"), str) else None,
            tool_calls=tool_calls_from_openai(out.get("tool_calls")),
            source="log",
        )
    else:
        bo = ModelOutput(text=str(out), source="log")
    if bo is None:
        return None
    bo.model = bo.model or model
    bo.input_tokens = (
        bo.input_tokens
        or usage.get("input")
        or usage.get("promptTokens")
        or usage.get("prompt_tokens")
    )
    bo.output_tokens = (
        bo.output_tokens
        or usage.get("output")
        or usage.get("completionTokens")
        or usage.get("completion_tokens")
    )
    bo.latency_ms = latency_ms
    return bo


def load_langfuse(path: Path) -> list[TestCase]:
    """Load Langfuse generations as test cases."""
    cases = []
    for g in _generations(read_json_records(path)):
        messages, tools = _messages(g.get("input"))
        if not messages:
            continue
        meta = dict(g.get("metadata") or {}) if isinstance(g.get("metadata"), dict) else {}
        prompt_id = g.get("promptName") or meta.get("prompt_id") or g.get("name") or "default"
        params = {k: v for k, v in (g.get("modelParameters") or {}).items() if k in PARAM_KEYS}
        latency = g.get("latency")
        latency_ms = float(latency) * 1000 if isinstance(latency, (int, float)) else None
        usage = g.get("usage") or g.get("usageDetails") or {}
        meta.update({k: g[k] for k in ("id", "traceId") if g.get(k)})
        if g.get("model"):
            meta["logged_model"] = g["model"]
        cases.append(
            TestCase(
                prompt_id=str(prompt_id),
                messages=messages,
                tools=tools_from_openai(tools),
                params=params,
                baseline_output=_output(g.get("output"), usage, g.get("model"), latency_ms),
                tags=[str(t) for t in g.get("tags") or []],
                metadata=meta,
            )
        )
    return cases
