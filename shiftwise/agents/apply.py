"""Applying accepted fixes to user files (only ever after explicit confirmation)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


class ApplyError(Exception):
    """A fix can't be applied safely."""


@dataclass
class ApplyPlan:
    """What applying one fix would change."""

    prompt_id: str
    path: Path
    old_content: str
    new_content: str


def safe_path(base: Path, raw: str) -> Path:
    """Resolve ``raw`` and refuse anything outside the project directory."""
    p = Path(raw)
    p = (p if p.is_absolute() else base / p).resolve()
    root = base.resolve()
    if p != root and root not in p.parents:
        raise ApplyError(f"{p} is outside the project directory {root}; refusing to write it.")
    if not p.is_file():
        raise ApplyError(f"{p} does not exist.")
    return p


def plan_apply(base: Path, fix: dict[str, Any]) -> ApplyPlan:
    """Work out the file edit for a fix, or raise ApplyError explaining why it can't be applied.

    The original prompt text must appear verbatim in the source file (exactly once); only that
    text is replaced, so prompts embedded in code or config files are edited in place.
    """
    if not fix.get("improved"):
        raise ApplyError("no improved prompt was found")
    if fix.get("after", {}).get("holdout_regressions"):
        raise ApplyError("the proposed prompt breaks holdout cases")
    if not fix.get("source_path"):
        raise ApplyError(
            "the prompt's source file is unknown. Set prompts.<id>.source in shiftwise.yaml, "
            f"or copy the prompt from {fix.get('fix_file', '.shiftwise/fixes/')} by hand"
        )
    path = safe_path(base, fix["source_path"])
    content = path.read_text(encoding="utf-8")
    original, revised = fix["original"], fix["revised"]
    if content.strip() == original.strip():  # the file is just the prompt
        new = revised.strip() + ("\n" if content.endswith("\n") else "")
        return ApplyPlan(fix["prompt_id"], path, content, new)
    count = content.count(original.strip())
    if count == 0:
        raise ApplyError(
            f"the current prompt text was not found in {path} (was it edited since the run?)"
        )
    if count > 1:
        raise ApplyError(f"the prompt text appears {count} times in {path}; apply it by hand")
    return ApplyPlan(
        fix["prompt_id"], path, content, content.replace(original.strip(), revised.strip(), 1)
    )


def write_plan(plan: ApplyPlan) -> None:
    """Write the planned content to disk."""
    plan.path.write_text(plan.new_content, encoding="utf-8")
