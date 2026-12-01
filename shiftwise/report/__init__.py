"""Report generation: HTML, Markdown and JSON under ``.shiftwise/reports/<run_id>/``."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from shiftwise.core.models import CaseResult, RunSummary, TestCase
from shiftwise.storage.db import workspace_dir

FORMATS = ("html", "md", "json")
FILENAMES = {"html": "report.html", "md": "report.md", "json": "report.json"}


@dataclass
class ReportData:
    """Everything a report renders."""

    summary: RunSummary
    results: list[CaseResult]
    cases: dict[str, TestCase]
    fixes: list[dict[str, Any]] = field(default_factory=list)
    optimize: dict[str, Any] | None = None


def report_dir(base: Path, run_id: str) -> Path:
    """``<base>/.shiftwise/reports/<run_id>``."""
    return workspace_dir(base) / "reports" / run_id


def write_reports(
    base: Path, data: ReportData, formats: tuple[str, ...] = FORMATS
) -> dict[str, Path]:
    """Render the requested formats and return their paths."""
    from shiftwise.report.html import render_html
    from shiftwise.report.json_report import render_json
    from shiftwise.report.markdown import render_markdown

    out_dir = report_dir(base, data.summary.run_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    renderers = {"html": render_html, "md": render_markdown, "json": render_json}
    paths: dict[str, Path] = {}
    for fmt in formats:
        path = out_dir / FILENAMES[fmt]
        path.write_text(renderers[fmt](data), encoding="utf-8")
        paths[fmt] = path
    return paths


def pct_delta(new: float, old: float) -> float | None:
    """Relative change from ``old`` to ``new`` (None when ``old`` is 0)."""
    if not old:
        return None
    return (new - old) / old


def top_regressions(results: list[CaseResult], n: int = 5) -> list[CaseResult]:
    """The ``n`` most severe failing cases."""
    from shiftwise.core.models import SEVERITY_ORDER

    failing = sorted(
        (r for r in results if not r.passed),
        key=lambda r: (-SEVERITY_ORDER[r.severity], r.prompt_id),
    )
    # One case per prompt first (most severe first), then fill with the rest.
    seen: set[str] = set()
    firsts = [r for r in failing if not (r.prompt_id in seen or seen.add(r.prompt_id))]  # type: ignore[func-returns-value]
    rest = [r for r in failing if r not in firsts]
    return (firsts + rest)[:n]


def failure_detail(r: CaseResult) -> str:
    """One-line human explanation of why a case failed."""
    if r.candidate.error:
        return f"candidate error: {r.candidate.error[:120]}"
    if r.baseline.error:
        return f"baseline error: {r.baseline.error[:120]}"
    parts = []
    for c in r.comparisons:
        if c.passed:
            continue
        d = c.details
        if c.comparator == "json_valid":
            parts.append("output is not valid JSON")
        elif c.comparator == "json_structure":
            changes = d.get("removed", []) + d.get("added", []) + d.get("changed", [])
            parts.append("JSON shape changed: " + ", ".join(changes[:3]))
        elif c.comparator == "json_schema":
            parts.append("schema: " + "; ".join(d.get("errors", [])[:2]))
        elif c.comparator == "tool_calls":
            if d.get("missing_all"):
                parts.append(
                    "expected tool call(s) missing: " + ", ".join(map(str, d.get("missing", [])))
                )
            else:
                parts.append("tool calls changed")
        elif c.comparator == "length":
            parts.append(f"length x{d.get('ratio')}")
        elif c.comparator == "semantic":
            parts.append(f"semantic similarity {d.get('similarity')}")
        elif c.comparator == "llm_judge":
            parts.append(f"judge score {c.score:.2f}")
        elif c.comparator == "refusal":
            parts.append("new refusal")
        else:
            parts.append(f"{c.comparator} failed")
    return "; ".join(parts) or "-"
