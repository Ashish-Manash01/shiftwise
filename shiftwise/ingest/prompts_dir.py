"""A folder of prompt templates plus ``cases.yaml`` (for teams with no logs).

Layout::

    prompts/
      summarize_ticket.txt          # user-message template with {{variables}}
      summarize_ticket.system.txt   # optional system-message template
      cases.yaml

``cases.yaml``::

    summarize_ticket:
      - ticket: "Invoice download returns 500"
        expected_output: "..."      # optional; reserved keys: expected_output, tags, params, id
      - ticket: "..."

Templates are plain ``{{name}}`` substitution. No code is ever executed.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

from shiftwise.core.models import Message, TestCase
from shiftwise.ingest.base import IngestError

VAR_RE = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")
RESERVED = {"expected_output", "tags", "params", "id"}
TEMPLATE_EXTS = (".txt", ".md")


def template_vars(template: str) -> list[str]:
    """Return the variable names used in a template, in order of first use."""
    seen: list[str] = []
    for name in VAR_RE.findall(template):
        if name not in seen:
            seen.append(name)
    return seen


def render(template: str, variables: dict[str, Any]) -> str:
    """Substitute ``{{name}}`` placeholders; missing variables raise IngestError."""

    def sub(m: re.Match[str]) -> str:
        name = m.group(1)
        if name not in variables:
            raise IngestError("template variable '{{" + name + "}}' has no value")
        return str(variables[name])

    return VAR_RE.sub(sub, template)


def _find_template(folder: Path, prompt_id: str, suffix: str = "") -> Path | None:
    for ext in TEMPLATE_EXTS:
        p = folder / f"{prompt_id}{suffix}{ext}"
        if p.is_file():
            return p
    return None


def load_prompts_dir(path: Path) -> list[TestCase]:
    """Load cases from a prompts directory."""
    cases_file = path / "cases.yaml"
    if not cases_file.is_file():
        cases_file = path / "cases.yml"
    if not cases_file.is_file():
        raise IngestError(f"{path}: expected a cases.yaml next to the templates")
    data = yaml.safe_load(cases_file.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise IngestError(f"{cases_file}: top level must map prompt_id -> list of cases")
    out: list[TestCase] = []
    for key, items in data.items():
        prompt_id = str(key)
        if isinstance(items, dict):
            items = items.get("cases", [])
        user_t = _find_template(path, prompt_id)
        if user_t is None:
            raise IngestError(
                f"{path}: no template {prompt_id}.txt or {prompt_id}.md for cases in cases.yaml"
            )
        system_t = _find_template(path, prompt_id, ".system")
        user_tmpl = user_t.read_text(encoding="utf-8")
        system_tmpl = system_t.read_text(encoding="utf-8") if system_t else None
        for i, item in enumerate(items or []):
            if not isinstance(item, dict):
                raise IngestError(f"{cases_file}: case {i} of '{prompt_id}' must be a mapping")
            variables = {k: v for k, v in item.items() if k not in RESERVED}
            try:
                msgs = []
                if system_tmpl is not None:
                    msgs.append(Message(role="system", content=render(system_tmpl, variables)))
                msgs.append(Message(role="user", content=render(user_tmpl, variables)))
            except IngestError as e:
                raise IngestError(f"{cases_file}: '{prompt_id}' case {i}: {e}") from e
            meta: dict[str, Any] = {"variables": variables, "template_path": str(user_t)}
            if system_t:
                meta["system_template_path"] = str(system_t)
            out.append(
                TestCase(
                    prompt_id=prompt_id,
                    messages=msgs,
                    expected_output=item.get("expected_output"),
                    params=dict(item.get("params") or {}),
                    tags=list(item.get("tags") or []),
                    metadata=meta,
                )
            )
    return out
