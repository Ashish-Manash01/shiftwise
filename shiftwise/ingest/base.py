"""Ingestion entry point: detect the format, load cases, dedup, sample, apply config."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from shiftwise.core.models import ModelOutput, TestCase, ToolSpec
from shiftwise.core.sampling import dedup, stratified_sample

if TYPE_CHECKING:
    from shiftwise.config import Config

Loader = Callable[[Path], list[TestCase]]
FORMATS = ("jsonl", "openai_chat", "csv", "langfuse", "helicone", "prompts_dir")


class IngestError(Exception):
    """Raised for unreadable or malformed input data."""


def _loader(fmt: str) -> Loader:
    if fmt == "jsonl":
        from shiftwise.ingest.jsonl import load_jsonl

        return load_jsonl
    if fmt == "openai_chat":
        from shiftwise.ingest.openai_chat import load_openai_chat

        return load_openai_chat
    if fmt == "csv":
        from shiftwise.ingest.csv_ingest import load_csv

        return load_csv
    if fmt == "prompts_dir":
        from shiftwise.ingest.prompts_dir import load_prompts_dir

        return load_prompts_dir
    if fmt == "langfuse":
        from shiftwise.ingest.langfuse import load_langfuse

        return load_langfuse
    if fmt == "helicone":
        from shiftwise.ingest.helicone import load_helicone

        return load_helicone
    raise IngestError(f"Unknown format '{fmt}'. Choose one of: {', '.join(FORMATS)}")


def read_json_records(path: Path) -> list[dict[str, Any]]:
    """Read a JSON array, a JSON object with a list under a common key, or JSONL."""
    text = path.read_text(encoding="utf-8-sig").strip()
    if not text:
        return []
    if text[0] == "[" or (text[0] == "{" and "\n{" not in text):
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            data = None
        if isinstance(data, list):
            return [r for r in data if isinstance(r, dict)]
        if isinstance(data, dict):
            for key in (
                "data",
                "items",
                "records",
                "observations",
                "generations",
                "requests",
                "traces",
            ):
                if isinstance(data.get(key), list):
                    return [r for r in data[key] if isinstance(r, dict)]
            return [data]
    records = []
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as e:
            raise IngestError(f"{path}:{lineno}: invalid JSON ({e.msg})") from e
        if isinstance(obj, dict):
            records.append(obj)
    return records


def detect_format(path: Path) -> str:
    """Guess the input format from the path and the first record."""
    if path.is_dir():
        return "prompts_dir"
    if path.suffix.lower() == ".csv":
        return "csv"
    records = read_json_records(path)
    if not records:
        return "jsonl"
    first = records[0]
    if "request" in first and ("response" in first or "request_body" in first):
        return "helicone" if "request_body" in first or "response_body" in first else "openai_chat"
    if "request_body" in first or "response_body" in first:
        return "helicone"
    if (
        first.get("type") in ("GENERATION", "generation")
        or "observations" in first
        or ("input" in first and "output" in first and "messages" not in first)
    ):
        return "langfuse"
    if "messages" in first and ("choices" in first or "response" in first or "model" in first):
        return "openai_chat"
    return "jsonl"


def tools_from_openai(tools: list[dict[str, Any]] | None) -> list[ToolSpec]:
    """Convert OpenAI-format tool definitions into ToolSpecs."""
    out = []
    for t in tools or []:
        fn = t.get("function", t)
        if "name" in fn:
            out.append(
                ToolSpec(
                    name=fn["name"],
                    description=fn.get("description"),
                    parameters=fn.get("parameters") or {"type": "object", "properties": {}},
                )
            )
    return out


def tool_calls_from_openai(calls: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Normalize OpenAI-format tool calls to ``{"id", "name", "arguments": dict}``."""
    out = []
    for c in calls or []:
        fn = c.get("function", c)
        args = fn.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args or "{}")
            except json.JSONDecodeError:
                args = {"_raw": args}
        out.append({"id": c.get("id"), "name": fn.get("name"), "arguments": args})
    return out


def baseline_from_openai_response(resp: dict[str, Any] | None) -> ModelOutput | None:
    """Build a log-sourced baseline from an OpenAI chat-completions response body."""
    if not resp or not isinstance(resp, dict):
        return None
    choices = resp.get("choices") or []
    if not choices:
        return None
    msg = choices[0].get("message") or {}
    usage = resp.get("usage") or {}
    return ModelOutput(
        text=msg.get("content"),
        tool_calls=tool_calls_from_openai(msg.get("tool_calls")),
        finish_reason=choices[0].get("finish_reason"),
        input_tokens=usage.get("prompt_tokens"),
        output_tokens=usage.get("completion_tokens"),
        model=resp.get("model"),
        source="log",
    )


def apply_config(cases: list[TestCase], config: Config | None) -> list[TestCase]:
    """Merge per-prompt tags and expected schemas from config into cases."""
    if config is None:
        return cases
    for c in cases:
        pc = config.prompts.get(c.prompt_id)
        if pc is None:
            continue
        for t in pc.tags:
            if t not in c.tags:
                c.tags.append(t)
        if c.expected_schema is None:
            c.expected_schema = config.schema_for(c.prompt_id)
    return cases


def ingest(
    source: str | Path,
    fmt: str | None = None,
    *,
    sample: int | None = None,
    seed: int = 42,
    stratify_by: str = "prompt_id",
    do_dedup: bool = True,
    config: Config | None = None,
) -> list[TestCase]:
    """Load cases from ``source`` and apply dedup, sampling and per-prompt config."""
    path = Path(source)
    if not path.exists():
        raise IngestError(f"Input not found: {path}")
    fmt = fmt or detect_format(path)
    if fmt != "prompts_dir" and path.is_dir():
        raise IngestError(f"{path} is a directory; use --format prompts_dir")
    try:
        cases = _loader(fmt)(path)
    except IngestError:
        raise
    except (ValueError, KeyError, TypeError) as e:
        raise IngestError(f"Could not read {path} as {fmt}: {e}") from e
    if do_dedup:
        cases = dedup(cases)
    if sample:
        cases = stratified_sample(cases, sample, seed=seed, stratify_by=stratify_by)
    return apply_config(cases, config)


def write_jsonl(cases: list[TestCase], path: Path) -> None:
    """Write cases in the native JSONL format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for c in cases:
            f.write(c.model_dump_json(exclude_defaults=True) + "\n")
