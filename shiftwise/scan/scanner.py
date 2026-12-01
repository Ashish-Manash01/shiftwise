"""Deprecation watcher: find model ids in a codebase and flag upcoming retirements.

Uses the bundled ``shiftwise/data/deprecations.yaml`` (never scraped). With ``--live`` the
official OpenAI List Models API's ``shutdown_date`` field overrides it for OpenAI models.
"""

from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass
from datetime import date
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

SCAN_EXTS = {".py", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".go", ".yaml", ".yml", ".json"}
SCAN_NAMES = {".env.example"}
SKIP_DIRS = {
    ".git",
    "node_modules",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    ".shiftwise",
    "dist",
    "build",
    ".tox",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "site-packages",
    ".next",
    "target",
}
MAX_FILE_BYTES = 2_000_000
# Generic model-id shapes, used to spot floating aliases of models not in the table.
_GENERIC = re.compile(
    r"(?<![\w.\-/])((?:chatgpt|gpt|claude|gemini)-[a-z0-9](?:[a-z0-9.\-]*[a-z0-9])?|o[1-9](?:-[a-z0-9]+)*)(?![\w.\-])"
)
_DATED = re.compile(r"-\d{4}-\d{2}-\d{2}$|-\d{8}$|-\d{3,4}$")
_FLOATING_CLAUDE = re.compile(r"^claude-(?:opus|sonnet|haiku)-4-5$")


@dataclass
class Finding:
    """One model reference in the code."""

    path: str
    line: int
    model: str
    kind: str  # "deprecation" | "floating_alias"
    level: str  # ERROR | WARN | INFO
    shutdown: str | None = None
    days_remaining: int | None = None
    replacement: str | None = None
    note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DeprecationEntry:
    """One row of the bundled retirement table."""

    ids: list[str]
    shutdown: date
    replacement: str | None
    note: str | None = None


@lru_cache(maxsize=1)
def _bundled() -> dict[str, Any]:
    text = (
        resources.files("shiftwise.data").joinpath("deprecations.yaml").read_text(encoding="utf-8")
    )
    data: dict[str, Any] = yaml.safe_load(text)
    return data


def load_deprecations() -> list[DeprecationEntry]:
    """Parse the bundled retirement table."""
    out = []
    for m in _bundled().get("models", []):
        shutdown = (
            m["shutdown"]
            if isinstance(m["shutdown"], date)
            else date.fromisoformat(str(m["shutdown"]))
        )
        out.append(DeprecationEntry(list(m["ids"]), shutdown, m.get("replacement"), m.get("note")))
    return out


def deprecations_meta() -> dict[str, Any]:
    """``last_verified`` and ``sources`` of the bundled table."""
    d = _bundled()
    return {"last_verified": str(d.get("last_verified")), "sources": d.get("sources", {})}


def _bare(model_id: str) -> str:
    return model_id.split("/", 1)[1] if "/" in model_id else model_id


def build_index(entries: list[DeprecationEntry]) -> dict[str, DeprecationEntry]:
    """Map bare model ids (no provider prefix) to their retirement entry."""
    index: dict[str, DeprecationEntry] = {}
    for e in entries:
        for i in e.ids:
            index[_bare(i)] = e
    return index


def known_regex(ids: list[str]) -> re.Pattern[str]:
    """Regex matching any known bare id as a whole token (optionally provider-prefixed)."""
    alts = "|".join(re.escape(i) for i in sorted(set(ids), key=len, reverse=True))
    return re.compile(rf"(?<![\w.\-])(?:(?:openai|anthropic|google|models)/)?({alts})(?![\w.\-])")


def is_floating_alias(model: str, dated_bases: set[str]) -> str | None:
    """Return why ``model`` is a floating (unpinned) alias, or None."""
    if model.endswith("-latest"):
        return "'-latest' aliases change without notice"
    if _FLOATING_CLAUDE.match(model):
        return "Claude 4.5 short aliases move to the latest dated snapshot; pin a dated id"
    if not _DATED.search(model) and model in dated_bases:
        return "unpinned alias of a dated snapshot; pin the dated id for reproducible behaviour"
    return None


def iter_files(root: Path) -> list[Path]:
    """Files to scan under ``root`` (or ``root`` itself if it's a file)."""
    if root.is_file():
        return [root]
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.endswith(".egg-info")]
        for name in filenames:
            p = Path(dirpath) / name
            if (
                p.suffix.lower() in SCAN_EXTS or name in SCAN_NAMES or name.endswith(".env.example")
            ) and (p.stat().st_size <= MAX_FILE_BYTES):
                files.append(p)
    return sorted(files)


def level_for(shutdown: date, today: date, fail_within_days: int) -> tuple[str, int]:
    """ERROR if already shut down, WARN within the window, INFO otherwise."""
    days = (shutdown - today).days
    if days < 0:
        return "ERROR", days
    if days <= fail_within_days:
        return "WARN", days
    return "INFO", days


def scan(
    root: Path,
    *,
    fail_within_days: int = 30,
    today: date | None = None,
    overrides: dict[str, date] | None = None,
) -> list[Finding]:
    """Scan ``root`` for model ids. ``overrides`` maps bare OpenAI ids to live shutdown dates."""
    today = today or date.today()
    entries = load_deprecations()
    index = build_index(entries)
    live = dict(overrides or {})
    ids = list(index) + list(live)
    pattern = known_regex(ids)
    dated_bases = {_DATED.sub("", i) for i in ids if _DATED.search(i)}
    findings: list[Finding] = []
    base = root if root.is_dir() else root.parent
    for path in iter_files(root):
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        rel = str(path.relative_to(base)) if path.is_relative_to(base) else str(path)
        for lineno, line in enumerate(text.splitlines(), 1):
            seen: set[str] = set()
            for m in pattern.finditer(line):
                model = m.group(1)
                if model in seen:
                    continue
                seen.add(model)
                entry = index.get(model)
                shutdown = live.get(model) or (entry.shutdown if entry else None)
                if shutdown is None:
                    continue
                level, days = level_for(shutdown, today, fail_within_days)
                note = entry.note if entry else None
                if model in live:
                    note = (note + "; " if note else "") + "shutdown date from the OpenAI API"
                findings.append(
                    Finding(
                        rel,
                        lineno,
                        model,
                        "deprecation",
                        level,
                        shutdown.isoformat(),
                        days,
                        entry.replacement if entry else None,
                        note,
                    )
                )
            for m in _GENERIC.finditer(line):
                model = m.group(1)
                why = is_floating_alias(model, dated_bases)
                if why and model not in seen:
                    seen.add(model)
                    findings.append(Finding(rel, lineno, model, "floating_alias", "WARN", note=why))
                elif why:
                    # Already reported as a deprecation: just append the alias warning to it.
                    for f in reversed(findings):
                        if f.path == rel and f.line == lineno and f.model == model:
                            f.note = (f.note + "; " if f.note else "") + why
                            break
    order = {"ERROR": 0, "WARN": 1, "INFO": 2}
    findings.sort(
        key=lambda f: (
            order[f.level],
            f.days_remaining if f.days_remaining is not None else 99999,
            f.path,
            f.line,
        )
    )
    return findings


def should_fail(findings: list[Finding]) -> bool:
    """CI failure: any retired model, or a retirement inside the window (aliases only warn)."""
    return any(f.kind == "deprecation" and f.level in ("ERROR", "WARN") for f in findings)


def fetch_openai_shutdowns(client: Any = None) -> dict[str, date]:
    """Read ``shutdown_date`` for each model from the official OpenAI List Models API."""
    if client is None:
        from openai import OpenAI

        from shiftwise.providers.base import get_api_key

        client = OpenAI(api_key=get_api_key("openai", "OPENAI_API_KEY"), max_retries=2)
    out: dict[str, date] = {}
    for m in client.models.list():
        raw = getattr(m, "shutdown_date", None)
        if raw is None and hasattr(m, "model_extra"):
            raw = (m.model_extra or {}).get("shutdown_date")
        if not raw:
            continue
        if isinstance(raw, (int, float)):
            out[m.id] = date.fromtimestamp(raw)
        else:
            try:
                out[m.id] = date.fromisoformat(str(raw)[:10])
            except ValueError:
                continue
    return out
